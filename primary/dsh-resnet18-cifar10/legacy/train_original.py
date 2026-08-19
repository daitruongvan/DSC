"""Original trainer snapshot; architecture helpers are reused by train_one_run.py."""

from __future__ import print_function

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

from models.binarized_modules import BinarizeConv2dXNOR, BinarizeLinearXNOR


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "data"
DEFAULT_CHECKPOINT = SCRIPT_DIR / "checkpoints" / "cifar10_resnet18_best.pt"


parser = argparse.ArgumentParser(description="Binary ResNet18 CIFAR10 with STE or DSH")
parser.add_argument("--batch-size", type=int, default=128, metavar="N")
parser.add_argument("--test-batch-size", type=int, default=512, metavar="N")
parser.add_argument("--epochs", type=int, default=200, metavar="N")
parser.add_argument("--lr", type=float, default=0.001, metavar="LR")
parser.add_argument("--weight-decay", type=float, default=5e-4)
parser.add_argument("--no-cuda", action="store_true", default=False)
parser.add_argument("--seed", type=int, default=1, metavar="S")
parser.add_argument("--log-interval", type=int, default=100, metavar="N")
parser.add_argument("--limit-train-batches", type=int, default=0)
parser.add_argument("--limit-test-batches", type=int, default=0)
parser.add_argument("--num-workers", type=int, default=2)
parser.add_argument("--prefetch-factor", type=int, default=4)
parser.add_argument("--persistent-workers", dest="persistent_workers", action="store_true")
parser.add_argument("--no-persistent-workers", dest="persistent_workers", action="store_false")
parser.set_defaults(persistent_workers=True)
parser.add_argument("--amp", dest="amp", action="store_true")
parser.add_argument("--no-amp", dest="amp", action="store_false")
parser.set_defaults(amp=False)
parser.add_argument("--save-best", type=str, default=str(DEFAULT_CHECKPOINT))
parser.add_argument("--metrics-jsonl", type=str, default="")
parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
parser.add_argument(
    "--benchmark-mode",
    type=str,
    default="literature",
    choices=["literature", "full_binary", "first_fp_last_binary"],
)
parser.add_argument("--input-mode", type=str, default="normalized", choices=["normalized", "binary"])
parser.add_argument("--input-threshold", type=int, default=127)

parser.add_argument("--dsh-alpha-init", type=float, default=0.03)
parser.add_argument("--dsh-eta", type=float, default=0.002)
parser.add_argument("--dsh-ema-decay", type=float, default=0.9)
parser.add_argument("--dsh-last-eta-mult", type=float, default=0.7)
parser.add_argument(
    "--dsh-target-layers",
    type=str,
    default="all",
    help='Comma-separated binary layer names to apply DSH updates (for example layer4.1.conv2,fc). Use "all" for every binary layer.',
)
parser.add_argument("--surrogate", type=str, default="dsh", choices=["dsh", "ste"])


BINARY_LAYER_TYPES = (BinarizeConv2dXNOR, BinarizeLinearXNOR)


def _cifar10_train_transform(input_mode: str, threshold: int):
    aug = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    if input_mode == "binary":
        tail = [
            transforms.PILToTensor(),
            transforms.Lambda(lambda t: (t > threshold).to(torch.float32).mul(2.0).sub(1.0)),
        ]
    else:
        tail = [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    return transforms.Compose(aug + tail)


def _cifar10_test_transform(input_mode: str, threshold: int):
    if input_mode == "binary":
        return transforms.Compose(
            [
                transforms.PILToTensor(),
                transforms.Lambda(lambda t: (t > threshold).to(torch.float32).mul(2.0).sub(1.0)),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )


def _make_conv(
    in_ch: int,
    out_ch: int,
    *,
    stride: int,
    dsh_alpha_init: float,
    dsh_ema_decay: float,
    binarize_input: bool,
):
    return BinarizeConv2dXNOR(
        in_ch,
        out_ch,
        kernel_size=3,
        stride=stride,
        padding=1,
        binarize_input=binarize_input,
        xnor_scale=True,
        dsh_alpha_init=dsh_alpha_init,
        dsh_ema_decay=dsh_ema_decay,
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        in_planes,
        planes,
        stride,
        *,
        dsh_alpha_init: float,
        dsh_ema_decay: float,
        full_binary: bool,
    ):
        super().__init__()
        self.conv1 = _make_conv(
            in_planes,
            planes,
            stride=stride,
            dsh_alpha_init=dsh_alpha_init,
            dsh_ema_decay=dsh_ema_decay,
            binarize_input=full_binary or (in_planes != 3),
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.act1 = nn.Hardtanh()
        self.conv2 = _make_conv(
            planes,
            planes,
            stride=1,
            dsh_alpha_init=dsh_alpha_init,
            dsh_ema_decay=dsh_ema_decay,
            binarize_input=True,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.act2 = nn.Hardtanh()

        self.shortcut = nn.Identity()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                BinarizeConv2dXNOR(
                    in_planes,
                    planes,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    binarize_input=True,
                    xnor_scale=True,
                    dsh_alpha_init=dsh_alpha_init,
                    dsh_ema_decay=dsh_ema_decay,
                ),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + self.shortcut(x)
        out = self.act2(out)
        return out


class BinaryResNet18CIFAR(nn.Module):
    def __init__(self, *, dsh_alpha_init: float, dsh_ema_decay: float, benchmark_mode: str):
        super().__init__()
        first_binary = benchmark_mode == "full_binary"
        last_binary = benchmark_mode in ("full_binary", "first_fp_last_binary")
        full_binary = benchmark_mode != "literature"
        self.benchmark_mode = benchmark_mode

        if first_binary:
            self.conv1 = BinarizeConv2dXNOR(
                3,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
                binarize_input=False,
                xnor_scale=True,
                dsh_alpha_init=dsh_alpha_init,
                dsh_ema_decay=dsh_ema_decay,
            )
        else:
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.act1 = nn.Hardtanh()

        self.in_planes = 64
        self.layer1 = self._make_layer(64, blocks=2, stride=1, dsh_alpha_init=dsh_alpha_init, dsh_ema_decay=dsh_ema_decay, full_binary=full_binary)
        self.layer2 = self._make_layer(128, blocks=2, stride=2, dsh_alpha_init=dsh_alpha_init, dsh_ema_decay=dsh_ema_decay, full_binary=full_binary)
        self.layer3 = self._make_layer(256, blocks=2, stride=2, dsh_alpha_init=dsh_alpha_init, dsh_ema_decay=dsh_ema_decay, full_binary=full_binary)
        self.layer4 = self._make_layer(512, blocks=2, stride=2, dsh_alpha_init=dsh_alpha_init, dsh_ema_decay=dsh_ema_decay, full_binary=full_binary)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        if last_binary:
            self.fc = BinarizeLinearXNOR(
                512,
                10,
                binarize_input=True,
                xnor_scale=True,
                xnor_global_alpha=True,
                dsh_alpha_init=dsh_alpha_init,
                dsh_ema_decay=dsh_ema_decay,
            )
        else:
            self.fc = nn.Linear(512, 10, bias=False)

    def _make_layer(self, planes, blocks, stride, *, dsh_alpha_init: float, dsh_ema_decay: float, full_binary: bool):
        layers = []
        layers.append(
            BasicBlock(
                self.in_planes,
                planes,
                stride,
                dsh_alpha_init=dsh_alpha_init,
                dsh_ema_decay=dsh_ema_decay,
                full_binary=full_binary,
            )
        )
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(
                BasicBlock(
                    self.in_planes,
                    planes,
                    1,
                    dsh_alpha_init=dsh_alpha_init,
                    dsh_ema_decay=dsh_ema_decay,
                    full_binary=full_binary,
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def _state_dict_cpu(m: nn.Module):
    return {k: v.detach().cpu() for k, v in m.state_dict().items()}


def _state_dict_org_cpu(m: nn.Module):
    param_map = dict(m.named_parameters())
    out = {}
    for k, v in m.state_dict().items():
        p = param_map.get(k)
        if p is not None and hasattr(p, "org"):
            out[k] = p.org.detach().cpu()
        else:
            out[k] = v.detach().cpu()
    return out


def _save_best(path, epoch, acc, model: nn.Module, optimizer, args_dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_acc": float(acc),
            "state_dict": _state_dict_cpu(model),
            "state_dict_org": _state_dict_org_cpu(model),
            "optimizer": optimizer.state_dict(),
            "args": args_dict,
            "model_cfg": {
                "arch": "binary_resnet18_cifar10",
            },
        },
        path,
    )


def _layer_metrics(model: nn.Module) -> dict:
    layers = {}
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, BINARY_LAYER_TYPES):
                w_org = getattr(module.weight, "org", None)
                if w_org is None:
                    continue
                alpha = float(getattr(module, "alpha", 0.0))
                flip = float(getattr(module, "flip_ema", 0.0))
                grad = float(getattr(module, "grad_ema", 0.0))
                grad_ref = float(getattr(module, "grad_ref_ema", 0.0))
                mask_frac = float((w_org.abs() <= alpha).float().mean().item())
                layers[name] = {
                    "dsh_alpha": alpha,
                    "flip_ema": flip,
                    "grad_ema": grad,
                    "grad_ref": grad_ref,
                    "mask_frac": mask_frac,
                }
    return layers


def _append_jsonl(path: str, obj: dict):
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _resolve_dsh_target_layers(model: nn.Module, spec: str) -> set[str]:
    available = [name for name, module in model.named_modules() if isinstance(module, BINARY_LAYER_TYPES)]
    raw = str(spec).strip()
    if raw.lower() in ("all", "*", ""):
        return set(available)
    requested = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(
            f"Unknown --dsh-target-layers: {unknown}. Available binary layers: {available}"
        )
    return set(requested)


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    epoch,
    log_interval,
    *,
    dsh_eta,
    dsh_last_eta_mult,
    surrogate,
    dsh_target_layers,
    limit_train_batches,
    amp_scaler,
    use_amp,
    non_blocking,
):
    model.train()
    for batch_idx, (data, target) in enumerate(loader):
        data = data.to(device, non_blocking=non_blocking)
        target = target.to(device, non_blocking=non_blocking)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            output = model(data)
            loss = criterion(output, target)

        if amp_scaler is not None:
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(optimizer)
        else:
            loss.backward()

        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, BINARY_LAYER_TYPES) and module.weight.grad is not None:
                    g = module.weight.grad.abs().mean().item()
                    module.grad_ema = module.ema_decay * module.grad_ema + (1 - module.ema_decay) * g
                    module.grad_ref_ema = max(float(module.grad_ref_ema) * float(module.ema_decay), float(g))

        for p in model.parameters():
            if hasattr(p, "org"):
                p.data.copy_(p.org)

        if amp_scaler is not None:
            amp_scaler.step(optimizer)
            amp_scaler.update()
        else:
            optimizer.step()

        for p in model.parameters():
            if hasattr(p, "org"):
                p.org.copy_(p.data.clamp_(-1, 1))

        if batch_idx % log_interval == 0:
            print(
                "Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(
                    epoch,
                    batch_idx * len(data),
                    len(loader.dataset),
                    100.0 * batch_idx / len(loader),
                    loss.item(),
                )
            )

        if int(limit_train_batches) > 0 and (batch_idx + 1) >= int(limit_train_batches):
            break

    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, BINARY_LAYER_TYPES):
                continue

            if surrogate == "ste":
                module.alpha = 1.0
                continue

            if name not in dsh_target_layers:
                module.alpha = 1.0
                continue

            F = float(module.flip_ema)
            G = float(module.grad_ema)
            grad_ref = float(module.grad_ref_ema)
            denom = max(grad_ref, 1e-12)
            G_norm = min(G / denom, 1.0)
            S = (1 - F) * (1 - G_norm)
            eta = float(dsh_eta)
            if name.endswith("fc"):
                eta *= float(dsh_last_eta_mult)
            old_alpha = float(module.alpha)
            module.alpha = min(old_alpha + eta * S, 1.0)
            print(
                f"DSH epoch_update[{name}]: alpha {old_alpha:.4f} -> {float(module.alpha):.4f} "
                f"(eta={eta:.4g}, S={S:.4f}, F={F:.4f}, G_norm={G_norm:.4f}, grad_ref={grad_ref:.6g})"
            )


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion, device, limit_test_batches: int = 0, *, use_amp: bool = False, non_blocking: bool = False):
    model.eval()
    test_loss = 0.0
    correct = 0
    total = len(loader.dataset)
    seen_samples = 0

    for batch_idx, (data, target) in enumerate(loader):
        data = data.to(device, non_blocking=non_blocking)
        target = target.to(device, non_blocking=non_blocking)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            output = model(data)
            test_loss += criterion(output, target).item()
        pred = output.data.max(1, keepdim=True)[1]
        correct += pred.eq(target.data.view_as(pred)).sum().item()
        seen_samples += int(target.size(0))

        if int(limit_test_batches) > 0 and (batch_idx + 1) >= int(limit_test_batches):
            break

    denom_batches = int(limit_test_batches) if int(limit_test_batches) > 0 else len(loader)
    denom_batches = max(denom_batches, 1)
    eval_total = seen_samples if int(limit_test_batches) > 0 else total
    avg_loss = test_loss / denom_batches
    acc = 100.0 * correct / max(eval_total, 1)
    print("\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n".format(avg_loss, correct, eval_total, acc))
    return acc


def main():
    args = parser.parse_args()
    use_cuda = (not args.no_cuda) and torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")

    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.benchmark = True

    use_amp = bool(use_cuda and args.amp)
    num_workers = int(args.num_workers) if use_cuda else 0
    pin_memory = bool(use_cuda)
    kwargs = {
        "num_workers": max(num_workers, 0),
        "pin_memory": pin_memory,
    }
    if max(num_workers, 0) > 0:
        kwargs["persistent_workers"] = bool(args.persistent_workers)
        kwargs["prefetch_factor"] = max(2, int(args.prefetch_factor))

    train_transform = _cifar10_train_transform(args.input_mode, args.input_threshold)
    test_transform = _cifar10_test_transform(args.input_mode, args.input_threshold)
    data_root = str(Path(args.data_root))

    train_loader = torch.utils.data.DataLoader(
        datasets.CIFAR10(data_root, train=True, download=True, transform=train_transform),
        batch_size=args.batch_size,
        shuffle=True,
        **kwargs,
    )
    test_loader = torch.utils.data.DataLoader(
        datasets.CIFAR10(data_root, train=False, download=True, transform=test_transform),
        batch_size=args.test_batch_size,
        shuffle=False,
        **kwargs,
    )

    model = BinaryResNet18CIFAR(
        dsh_alpha_init=args.dsh_alpha_init,
        dsh_ema_decay=args.dsh_ema_decay,
        benchmark_mode=args.benchmark_mode,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))

    if args.surrogate == "ste":
        dsh_target_layers = set()
    else:
        dsh_target_layers = _resolve_dsh_target_layers(model, args.dsh_target_layers)

    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, BINARY_LAYER_TYPES):
                if args.surrogate == "ste" or name not in dsh_target_layers:
                    module.alpha = 1.0

    print(f"Benchmark mode: {args.benchmark_mode}")
    print(f"Surrogate: {args.surrogate}")
    print(f"AMP: {'on' if use_amp else 'off'} | workers: {kwargs['num_workers']} | prefetch: {kwargs.get('prefetch_factor', 'n/a')}")
    print(f"Binary layers for DSH update: {sorted(dsh_target_layers) if dsh_target_layers else 'none'}")

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch,
            args.log_interval,
            dsh_eta=args.dsh_eta,
            dsh_last_eta_mult=args.dsh_last_eta_mult,
            surrogate=args.surrogate,
            dsh_target_layers=dsh_target_layers,
            limit_train_batches=args.limit_train_batches,
            amp_scaler=amp_scaler,
            use_amp=use_amp,
            non_blocking=pin_memory,
        )

        acc = evaluate(
            model,
            test_loader,
            criterion,
            device,
            limit_test_batches=args.limit_test_batches,
            use_amp=use_amp,
            non_blocking=pin_memory,
        )
        scheduler.step()

        _append_jsonl(
            args.metrics_jsonl,
            {
                "epoch": int(epoch),
                "acc": float(acc),
                "best_acc_so_far": float(best_acc),
                "surrogate": str(args.surrogate),
                "benchmark_mode": str(args.benchmark_mode),
                "input_mode": str(args.input_mode),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "dsh_alpha_init": float(args.dsh_alpha_init),
                "dsh_eta": float(args.dsh_eta),
                "dsh_last_eta_mult": float(args.dsh_last_eta_mult),
                "dsh_target_layers": sorted(dsh_target_layers),
                "limit_train_batches": int(args.limit_train_batches),
                "limit_test_batches": int(args.limit_test_batches),
                "num_workers": int(kwargs["num_workers"]),
                "prefetch_factor": int(kwargs.get("prefetch_factor", 0)),
                "amp": bool(use_amp),
                "seed": int(args.seed),
                "layers": _layer_metrics(model),
            },
        )

        if acc > best_acc:
            best_acc = acc
            _save_best(args.save_best, epoch, best_acc, model, optimizer, vars(args))
            print(f"Saved best checkpoint to {args.save_best} (epoch={epoch}, acc={best_acc:.2f}%)")


if __name__ == "__main__":
    main()
