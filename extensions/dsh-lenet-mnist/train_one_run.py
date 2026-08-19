from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.binarized_modules import BinarizeConv2dXNOR, BinarizeLinearXNOR, reste_order_at_epoch
from utils.protocol import (
    append_jsonl,
    build_scheduler,
    environment_manifest,
    seed_everything,
    seed_worker,
    split_indices,
    write_json,
)


ROOT = Path(__file__).resolve().parent

DSH_VARIANTS = (
    "full",
    "flip_only",
    "grad_only",
    "additive_score",
    "no_ema",
    "no_reference",
    "ema_reference",
    "fixed_alpha",
)


def controller_components(
    variant: str,
    *,
    flip_ema: float,
    flip_last: float,
    grad_ema: float,
    grad_last: float,
    grad_reference: float,
    ema_reference: float,
) -> dict[str, float | str]:
    """Pure, testable definition of every predeclared DSH ablation."""
    if variant not in DSH_VARIANTS:
        raise ValueError(f"Unknown DSH variant: {variant}")
    flip_used = flip_last if variant == "no_ema" else flip_ema
    grad_used = grad_last if variant == "no_ema" else grad_ema
    if variant == "no_reference":
        reference_used = 1.0
        grad_norm = min(max(grad_used, 0.0), 1.0)
        reference_source = "none; direct clip of gradient signal"
    else:
        reference_used = ema_reference if variant == "ema_reference" else grad_reference
        grad_norm = min(max(grad_used, 0.0) / max(reference_used, 1e-12), 1.0)
        reference_source = "pure_ema_beta_0.99" if variant == "ema_reference" else "decayed_max"
    flip_term = 1.0 - min(max(flip_used, 0.0), 1.0)
    grad_term = 1.0 - grad_norm
    if variant == "flip_only":
        score = flip_term
        formula = "1-F"
    elif variant == "grad_only":
        score = grad_term
        formula = "1-G_norm"
    elif variant == "additive_score":
        score = 1.0 - (min(max(flip_used, 0.0), 1.0) + grad_norm) / 2.0
        formula = "1-(F+G_norm)/2"
    else:
        score = flip_term * grad_term
        formula = "(1-F)*(1-G_norm)"
    return {
        "variant": variant,
        "flip_used": float(flip_used),
        "flip_source": "latest" if variant == "no_ema" else "ema",
        "grad_used": float(grad_used),
        "grad_source": "latest" if variant == "no_ema" else "ema",
        "reference_used": float(reference_used),
        "reference_source": reference_source,
        "grad_norm": float(grad_norm),
        "score": float(min(max(score, 0.0), 1.0)),
        "score_formula": formula,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review-ready DSH/STE LeNet-MNIST protocol")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True, help="Model/training seed")
    parser.add_argument("--split-seed", type=int, default=1729, help="Fixed across all STE/DSH runs")
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-scheduler", choices=["cosine", "step", "constant"], default="constant")
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--input-threshold", type=int, default=127)
    parser.add_argument("--surrogate", choices=["ste", "dsh", "reste"], required=True)
    parser.add_argument("--dsh-alpha-init", type=float, default=0.03)
    parser.add_argument("--dsh-eta", type=float, default=0.002)
    parser.add_argument("--dsh-ema-decay", type=float, default=0.9)
    parser.add_argument("--dsh-last-eta-mult", type=float, default=0.7)
    parser.add_argument("--dsh-variant", choices=DSH_VARIANTS, default="full")
    parser.add_argument("--reste-o-end", type=float, default=3.0)
    parser.add_argument("--reste-threshold", type=float, default=1.5)
    parser.add_argument("--reste-interval", type=float, default=0.1)
    parser.add_argument("--log-interval", type=int, default=2000)
    parser.add_argument("--limit-train-batches", type=int, default=0, help="Smoke tests only")
    parser.add_argument("--limit-eval-batches", type=int, default=0, help="Smoke tests only")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--overwrite-run", action="store_true")
    return parser.parse_args()


def mnist_transform(threshold: int):
    return transforms.Compose([
        transforms.PILToTensor(),
        transforms.Lambda(lambda t: (t > threshold).to(torch.float32).mul(2.0).sub(1.0)),
    ])


class Net(nn.Module):
    def __init__(self, alpha_init: float, ema_decay: float):
        super().__init__()
        self.conv1 = BinarizeConv2dXNOR(1, 32, kernel_size=3, padding=0, binarize_input=False, xnor_scale=True, dsh_alpha_init=alpha_init, dsh_ema_decay=ema_decay)
        self.act1 = nn.Hardtanh()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = BinarizeConv2dXNOR(32, 64, kernel_size=3, padding=0, binarize_input=True, xnor_scale=True, dsh_alpha_init=alpha_init, dsh_ema_decay=ema_decay)
        self.act2 = nn.Hardtanh()
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = BinarizeLinearXNOR(64 * 5 * 5, 128, binarize_input=True, xnor_scale=True, dsh_alpha_init=alpha_init, dsh_ema_decay=ema_decay)
        self.act3 = nn.Hardtanh()
        self.fc2 = BinarizeLinearXNOR(128, 10, binarize_input=True, xnor_scale=True, xnor_global_alpha=True, dsh_alpha_init=alpha_init, dsh_ema_decay=ema_decay)

    def forward(self, x):
        x = self.pool1(self.act1(self.conv1(x)))
        x = self.pool2(self.act2(self.conv2(x)))
        x = self.act3(self.fc1(x.view(x.size(0), -1)))
        return self.fc2(x)


def binary_layers(model: nn.Module):
    return [(name, module) for name, module in model.named_modules() if isinstance(module, (BinarizeConv2dXNOR, BinarizeLinearXNOR))]


def configure_surrogates(model: nn.Module, args) -> None:
    for name, module in binary_layers(model):
        is_target = name in {"fc1", "fc2"}
        module.surrogate = args.surrogate if is_target else "ste"
        module.reste_threshold = args.reste_threshold
        module.reste_interval = args.reste_interval
        if args.surrogate != "dsh" or not is_target:
            module.alpha = 1.0


def state_dict_org_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    params = dict(model.named_parameters())
    return {key: (params[key].org.detach().cpu() if key in params and hasattr(params[key], "org") else value.detach().cpu()) for key, value in model.state_dict().items()}


def save_checkpoint(path: Path, epoch: int, val_loss: float, val_acc: float, model, optimizer, scheduler, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "selected_by": "validation_accuracy",
        "epoch": epoch,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "state_dict_org": state_dict_org_cpu(model),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "args": vars(args),
    }, path)


def load_checkpoint(path: Path, model: nn.Module, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    org = checkpoint.get("state_dict_org") or {}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if hasattr(parameter, "org") and name in org:
                parameter.org.copy_(org[name].to(device=parameter.device, dtype=parameter.dtype))
                parameter.data.copy_(parameter.org)
    return checkpoint


def evaluate(model, loader, criterion, device, limit_batches: int = 0) -> dict[str, float | int]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    seen = 0
    batches = 0
    with torch.no_grad():
        for batch_index, (data, target) in enumerate(loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            loss_sum += float(loss.item()) * int(target.size(0))
            correct += int(output.argmax(dim=1).eq(target).sum().item())
            seen += int(target.size(0))
            batches += 1
            if limit_batches > 0 and batch_index + 1 >= limit_batches:
                break
    return {"loss": loss_sum / max(seen, 1), "accuracy": 100.0 * correct / max(seen, 1), "samples": seen, "batches": batches}


def train_epoch(model, loader, optimizer, criterion, device, args) -> tuple[dict, dict[str, dict], dict[str, dict]]:
    model.train()
    loss_sum = 0.0
    correct = 0
    seen = 0
    grad_values: dict[str, list[float]] = {name: [] for name, _ in binary_layers(model)}

    for batch_index, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        with torch.no_grad():
            for name, module in binary_layers(model):
                if module.weight.grad is None:
                    continue
                g = float(module.weight.grad.abs().mean().item())
                grad_values[name].append(g)
                module.grad_ema = module.ema_decay * module.grad_ema + (1 - module.ema_decay) * g
                module.grad_ref_ema = max(float(module.grad_ref_ema) * module.ema_decay, g)
                if getattr(module, "grad_ref_pure_ema", None) is None:
                    module.grad_ref_pure_ema = g
                else:
                    module.grad_ref_pure_ema = 0.99 * float(module.grad_ref_pure_ema) + 0.01 * g
            for parameter in model.parameters():
                if hasattr(parameter, "org"):
                    parameter.data.copy_(parameter.org)
        optimizer.step()
        with torch.no_grad():
            for parameter in model.parameters():
                if hasattr(parameter, "org"):
                    parameter.org.copy_(parameter.data.clamp_(-1, 1))

        n = int(target.size(0))
        loss_sum += float(loss.item()) * n
        correct += int(output.argmax(dim=1).eq(target).sum().item())
        seen += n
        if batch_index % args.log_interval == 0:
            print(f"train batch={batch_index}/{len(loader)} loss={loss.item():.6f}")
        if args.limit_train_batches > 0 and batch_index + 1 >= args.limit_train_batches:
            break

    controller_updates: dict[str, dict] = {}
    with torch.no_grad():
        for name, module in binary_layers(model):
            old_alpha = float(module.alpha)
            latest_grad = grad_values[name][-1] if grad_values[name] else 0.0
            components = controller_components(
                args.dsh_variant,
                flip_ema=float(module.flip_ema),
                flip_last=float(module.flip_rate_last),
                grad_ema=float(module.grad_ema),
                grad_last=float(latest_grad),
                grad_reference=float(module.grad_ref_ema),
                ema_reference=float(module.grad_ref_pure_ema or 0.0),
            )
            stability = float(components["score"])
            eta = args.dsh_eta * (args.dsh_last_eta_mult if name == "fc2" else 1.0)
            if args.surrogate != "dsh" or name not in {"fc1", "fc2"}:
                module.alpha = 1.0
            elif args.dsh_variant == "fixed_alpha":
                module.alpha = args.dsh_alpha_init
            else:
                module.alpha = min(old_alpha + eta * stability, 1.0)
            controller_updates[name] = {
                "alpha_before": old_alpha,
                "alpha_after": float(module.alpha),
                "eta_effective": 0.0 if args.dsh_variant == "fixed_alpha" else eta,
                "stability_score": stability,
                **components,
            }

    gradient_epoch: dict[str, dict] = {}
    for name, values in grad_values.items():
        mean = sum(values) / max(len(values), 1)
        variance = sum((value - mean) ** 2 for value in values) / max(len(values) - 1, 1)
        gradient_epoch[name] = {"batch_mean": mean, "batch_std": math.sqrt(variance), "batch_last": values[-1] if values else float("nan"), "observations": len(values)}
    train_metrics = {"loss": loss_sum / max(seen, 1), "accuracy": 100.0 * correct / max(seen, 1), "samples": seen}
    return train_metrics, gradient_epoch, controller_updates


def layer_metrics(model, gradient_epoch: dict[str, dict], controller_updates: dict[str, dict]) -> dict[str, dict]:
    result = {}
    with torch.no_grad():
        for name, module in binary_layers(model):
            grad_ref = float(module.grad_ref_ema)
            grad_ema = float(module.grad_ema)
            metrics = {
                "alpha": float(module.alpha),
                "flip_ema": float(module.flip_ema),
                "grad_ema": grad_ema,
                "grad_ref": grad_ref,
                "grad_ref_pure_ema": float(module.grad_ref_pure_ema or 0.0),
                "grad_norm": min(grad_ema / max(grad_ref, 1e-12), 1.0),
                "mask_frac": float((module.weight.org.abs() <= (module.reste_threshold if module.surrogate == "reste" else module.alpha)).float().mean().item()),
                "surrogate": module.surrogate,
                "reste_order": float(module.reste_order) if module.surrogate == "reste" else None,
                "reste_threshold": float(module.reste_threshold) if module.surrogate == "reste" else None,
                "reste_interval": float(module.reste_interval) if module.surrogate == "reste" else None,
                "weight_abs_mean": float(module.weight.org.abs().mean().item()),
                "weight_abs_max": float(module.weight.org.abs().max().item()),
                **module.flip_diagnostics(),
                "gradient_epoch": gradient_epoch.get(name, {}),
                "controller_update": controller_updates.get(name, {}),
            }
            result[name] = metrics
    return result


def main() -> None:
    args = parse_args()
    args.run_dir = args.run_dir.resolve()
    epoch_path = args.run_dir / "epoch_metrics.jsonl"
    existing_artifacts = [path for path in args.run_dir.iterdir()] if args.run_dir.exists() else []
    existing_artifacts = [path for path in existing_artifacts if path.name != "train.log"]
    if existing_artifacts and not args.overwrite_run:
        raise FileExistsError(f"Run directory is not empty: {args.run_dir}. Use --overwrite-run only for smoke tests.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite_run and epoch_path.exists():
        epoch_path.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    seed_everything(args.seed)
    transform = mnist_transform(args.input_threshold)
    full_train = datasets.MNIST(args.data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(args.data_root, train=False, download=True, transform=transform)
    train_ids, val_ids, split_manifest = split_indices(len(full_train), args.val_size, args.split_seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = {"num_workers": max(0, args.num_workers if device.type == "cuda" else 0), "pin_memory": device.type == "cuda", "worker_init_fn": seed_worker}
    train_loader = DataLoader(Subset(full_train, train_ids), batch_size=args.batch_size, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(Subset(full_train, val_ids), batch_size=args.eval_batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, shuffle=False, **loader_kwargs)

    model = Net(args.dsh_alpha_init, args.dsh_ema_decay).to(device)
    for name, module in binary_layers(model):
        module.enable_detailed_flip_tracking()
    configure_surrogates(model, args)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args.lr_scheduler, args.epochs, args.min_lr)
    protocol_valid = args.limit_train_batches == 0 and args.limit_eval_batches == 0
    write_json(args.run_dir / "split_manifest.json", split_manifest)
    write_json(args.run_dir / "run_manifest.json", {"schema_version": 2, "protocol_valid": protocol_valid, "test_policy": "evaluate selected checkpoint once after training", "selection_metric": "validation_accuracy", "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, "environment": environment_manifest(ROOT, device)})

    best_val = -float("inf")
    best_epoch = -1
    checkpoint_path = args.run_dir / "best_by_validation.pt"
    for epoch in range(1, args.epochs + 1):
        if args.surrogate == "reste":
            order = reste_order_at_epoch(epoch - 1, args.epochs, args.reste_o_end)
            for name, module in binary_layers(model):
                if name in {"fc1", "fc2"}:
                    module.reste_order = order
        lr_used = float(optimizer.param_groups[0]["lr"])
        train_metrics, gradient_epoch, controller_updates = train_epoch(model, train_loader, optimizer, criterion, device, args)
        validation = evaluate(model, val_loader, criterion, device, args.limit_eval_batches)
        selected = float(validation["accuracy"]) > best_val
        if selected:
            best_val = float(validation["accuracy"])
            best_epoch = epoch
            save_checkpoint(checkpoint_path, epoch, float(validation["loss"]), best_val, model, optimizer, scheduler, args)
        if scheduler is not None:
            scheduler.step()
        row = {
            "schema_version": 2,
            "epoch": epoch,
            "seed": args.seed,
            "split_seed": args.split_seed,
            "surrogate": args.surrogate,
            "dsh_variant": args.dsh_variant,
            "reste_order": order if args.surrogate == "reste" else None,
            "lr_used": lr_used,
            "lr_next": float(optimizer.param_groups[0]["lr"]),
            "train": train_metrics,
            "validation": validation,
            "selected_as_best": selected,
            "best_validation_accuracy_so_far": best_val,
            "best_epoch_so_far": best_epoch,
            "layers": layer_metrics(model, gradient_epoch, controller_updates),
        }
        append_jsonl(epoch_path, row)
        print(f"epoch={epoch} lr={lr_used:.6g} train_loss={train_metrics['loss']:.4f} val_loss={validation['loss']:.4f} val_acc={validation['accuracy']:.2f} selected={selected}")

    checkpoint = load_checkpoint(checkpoint_path, model, device)
    test = evaluate(model, test_loader, criterion, device, args.limit_eval_batches)
    write_json(args.run_dir / "test_metrics.json", {
        "schema_version": 2,
        "protocol_valid": protocol_valid,
        "test_evaluations": 1,
        "checkpoint_selected_by": "validation_accuracy",
        "selected_epoch": int(checkpoint["epoch"]),
        "selected_validation_loss": float(checkpoint["val_loss"]),
        "selected_validation_accuracy": float(checkpoint["val_acc"]),
        "test": test,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "surrogate": args.surrogate,
        "dsh_variant": args.dsh_variant,
    })
    print(f"FINAL TEST (one evaluation): epoch={checkpoint['epoch']} loss={test['loss']:.4f} accuracy={test['accuracy']:.2f}")


if __name__ == "__main__":
    main()
