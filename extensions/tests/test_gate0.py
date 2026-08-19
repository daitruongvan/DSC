from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    "dsh-mlp-mnist": {
        "benchmark": "MLP-MNIST",
        "split": (60000, 5000),
        "batch": 64,
        "lr": 4e-4,
        "scheduler": "constant (paper-matched; no scheduler)",
        "targets": ["fc1", "fc2"],
    },
    "dsh-lenet-mnist": {
        "benchmark": "LeNet-MNIST",
        "split": (60000, 5000),
        "batch": 64,
        "lr": 4e-4,
        "scheduler": "constant (paper-matched; no scheduler)",
        "targets": ["fc1", "fc2"],
    },
    "dsh-resnet18-cifar10": {
        "benchmark": "ResNet18-CIFAR10",
        "split": (50000, 5000),
        "batch": 512,
        "lr": 1e-4,
        "scheduler": "CosineAnnealingLR",
        "targets": ["fc"],
    },
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Gate0Tests(unittest.TestCase):
    def test_runner_implementation_is_identical_across_repositories(self):
        digests = {
            hashlib.sha256((ROOT / repo / "run_experiment.py").read_bytes()).hexdigest()
            for repo in REPOS
        }
        self.assertEqual(len(digests), 1)

    def test_split_is_reproducible_disjoint_and_shared(self):
        hashes = set()
        for index, repo in enumerate(REPOS):
            protocol = load_module(ROOT / repo / "utils" / "protocol.py", f"protocol_{index}")
            train_a, val_a, manifest_a = protocol.split_indices(100, 20, 1729)
            train_b, val_b, manifest_b = protocol.split_indices(100, 20, 1729)
            self.assertEqual((train_a, val_a), (train_b, val_b))
            self.assertFalse(set(train_a) & set(val_a))
            self.assertEqual(sorted(train_a + val_a), list(range(100)))
            self.assertEqual(manifest_a, manifest_b)
            hashes.add(manifest_a["indices_sha256"])
        self.assertEqual(len(hashes), 1)

    def test_forward_path_is_independent_of_surrogate_window(self):
        for index, repo in enumerate(REPOS):
            modules = load_module(
                ROOT / repo / "models" / "binarized_modules.py", f"binary_modules_{index}"
            )
            x = torch.tensor([-1.5, -0.5, 0.0, 0.2, 1.3])
            narrow = modules.binarized(x, 0.03)
            wide = modules.binarized(x, 1.0)
            torch.testing.assert_close(narrow, wide, rtol=0, atol=0)
            torch.testing.assert_close(
                narrow, torch.tensor([-1.0, -1.0, 1.0, 1.0, 1.0]), rtol=0, atol=0
            )

            layer = modules.BinarizeLinearXNOR(
                5, 3, binarize_input=False, xnor_scale=True, dsh_alpha_init=0.03
            ).eval()
            data = torch.arange(10, dtype=torch.float32).reshape(2, 5) / 10
            layer.alpha = 0.03
            output_narrow = layer(data)
            layer.alpha = 1.0
            output_wide = layer(data)
            torch.testing.assert_close(output_narrow, output_wide, rtol=0, atol=0)

    def test_backward_mask_matches_definition(self):
        for index, repo in enumerate(REPOS):
            modules = load_module(
                ROOT / repo / "models" / "binarized_modules.py", f"binary_backward_{index}"
            )
            x = torch.tensor([-1.5, -0.5, 0.0, 0.2, 1.3], requires_grad=True)
            modules.binarized(x, 0.2).sum().backward()
            torch.testing.assert_close(
                x.grad, torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0]), rtol=0, atol=0
            )

    def test_reste_forward_is_identical_to_existing_binary_forward(self):
        for index, repo in enumerate(REPOS):
            modules = load_module(
                ROOT / repo / "models" / "binarized_modules.py", f"reste_forward_{index}"
            )
            x = torch.tensor([-2.0, -0.1, 0.0, 0.1, 2.0])
            expected = modules.binarized(x, 1.0)
            actual = modules.reste_binarized(x, 3.0, 1.5, 0.1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_reste_backward_matches_official_rectified_power_rule(self):
        for index, repo in enumerate(REPOS):
            modules = load_module(
                ROOT / repo / "models" / "binarized_modules.py", f"reste_backward_{index}"
            )
            x = torch.tensor(
                [-2.0, -1.5, -0.5, -0.1, 0.0, 0.1, 0.5, 1.5, 2.0],
                requires_grad=True,
            )
            modules.reste_binarized(x, 2.0, 1.5, 0.1).sum().backward()
            central = math.sqrt(0.1) / 0.1
            expected = torch.tensor([
                0.0,
                0.5 / math.sqrt(1.5),
                0.5 / math.sqrt(0.5),
                central,
                central,
                central,
                0.5 / math.sqrt(0.5),
                0.5 / math.sqrt(1.5),
                0.0,
            ])
            torch.testing.assert_close(x.grad, expected, rtol=1e-6, atol=1e-6)

    def test_reste_order_uses_official_cosine_progression(self):
        for index, repo in enumerate(REPOS):
            modules = load_module(
                ROOT / repo / "models" / "binarized_modules.py", f"reste_schedule_{index}"
            )
            values = [modules.reste_order_at_epoch(epoch, 500, 3.0) for epoch in range(500)]
            self.assertEqual(values[0], 1.0)
            self.assertTrue(all(left <= right for left, right in zip(values, values[1:])))
            self.assertLess(values[-1], 3.0)
            self.assertGreater(values[-1], 2.99)

    def test_experiment_manifests_lock_the_protocol(self):
        for repo, expected in REPOS.items():
            manifest = json.loads((ROOT / repo / "experiment_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(manifest["benchmark"], expected["benchmark"])
            self.assertEqual(manifest["seeds"], list(range(2026, 2046)))
            self.assertEqual(manifest["split"]["split_seed"], 1729)
            self.assertEqual(manifest["split"]["validation_size"], expected["split"][1])
            self.assertEqual(manifest["batch_size"], expected["batch"])
            self.assertEqual(manifest["lr"], expected["lr"])
            self.assertEqual(manifest["lr_scheduler"], expected["scheduler"])
            self.assertEqual(manifest["dsh"]["target_layers"], expected["targets"])
            self.assertEqual(
                manifest["test_policy"],
                "Load the validation-selected checkpoint and evaluate the test set exactly once.",
            )

    def test_seed_level_resume_rejects_mismatched_or_tampered_runs(self):
        for index, repo in enumerate(REPOS):
            runner = load_module(ROOT / repo / "run_experiment.py", f"runner_{index}")
            with tempfile.TemporaryDirectory() as temp:
                run_dir = Path(temp)
                rows = [
                    {"epoch": 1, "selected_as_best": True, "validation": {"accuracy": 70.0, "loss": 1.0}},
                    {"epoch": 2, "selected_as_best": False, "validation": {"accuracy": 69.0, "loss": 0.9}},
                ]
                (run_dir / "epoch_metrics.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
                )
                (run_dir / "best_by_validation.pt").write_bytes(b"checkpoint")
                (run_dir / "split_manifest.json").write_text("{}", encoding="utf-8")
                expected = {"seed": 2026, "split_seed": 1729, "surrogate": "ste", "lr": 4e-4}
                manifest = {
                    "protocol_valid": True,
                    "selection_metric": "validation_accuracy",
                    "test_policy": "evaluate selected checkpoint once after training",
                    "args": dict(expected),
                }
                test = {
                    "protocol_valid": True,
                    "test_evaluations": 1,
                    "checkpoint_selected_by": "validation_accuracy",
                    "selected_epoch": 1,
                    "selected_validation_accuracy": 70.0,
                    "selected_validation_loss": 1.0,
                    "seed": 2026,
                    "split_seed": 1729,
                    "surrogate": "ste",
                }
                (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                (run_dir / "test_metrics.json").write_text(json.dumps(test), encoding="utf-8")
                self.assertTrue(runner.is_complete(run_dir, 2, False, expected))

                wrong_lr = dict(expected, lr=1e-3)
                self.assertFalse(runner.is_complete(run_dir, 2, False, wrong_lr))
                test["test_evaluations"] = 2
                (run_dir / "test_metrics.json").write_text(json.dumps(test), encoding="utf-8")
                self.assertFalse(runner.is_complete(run_dir, 2, False, expected))

    def test_checkpoint_and_test_policy_are_static_and_unambiguous(self):
        for repo in REPOS:
            source = (ROOT / repo / "train_one_run.py").read_text(encoding="utf-8")
            self.assertIn('selected = float(validation["accuracy"]) > best_val', source)
            self.assertEqual(source.count("test = evaluate(model, test_loader"), 1)
            self.assertLess(source.index("for epoch in range"), source.index("checkpoint = load_checkpoint"))
            self.assertLess(source.index("checkpoint = load_checkpoint"), source.index("test = evaluate(model, test_loader"))

    def test_latent_weights_are_restored_updated_and_clamped(self):
        for repo in REPOS:
            source = (ROOT / repo / "train_one_run.py").read_text(encoding="utf-8")
            restore = source.index("parameter.data.copy_(parameter.org)")
            step = source.index("optimizer.step()")
            clamp = source.index("parameter.org.copy_(parameter.data.clamp_(-1, 1))")
            self.assertLess(restore, step)
            self.assertLess(step, clamp)

    def test_dsh_scope_matches_the_locked_manifest(self):
        sources = {
            repo: (ROOT / repo / "train_one_run.py").read_text(encoding="utf-8")
            for repo in REPOS
        }
        self.assertNotIn('is_target = name in {"fc1", "fc2"}', sources["dsh-mlp-mnist"])
        self.assertIn('is_target = name in {"fc1", "fc2"}', sources["dsh-lenet-mnist"])
        self.assertIn('is_target = name == "fc"', sources["dsh-resnet18-cifar10"])

    def test_reste_is_wired_as_a_target_layer_only_baseline(self):
        for repo in REPOS:
            trainer = (ROOT / repo / "train_one_run.py").read_text(encoding="utf-8")
            runner = (ROOT / repo / "run_experiment.py").read_text(encoding="utf-8")
            script = ROOT / repo / "scripts" / "run_reste_baseline.sh"
            self.assertIn('choices=["ste", "dsh", "reste"]', trainer)
            self.assertIn('choices=["ste", "dsh", "reste"]', runner)
            self.assertIn('reste_order_at_epoch(epoch - 1, args.epochs, args.reste_o_end)', trainer)
            self.assertTrue(script.exists())
            self.assertIn('--surrogates reste', script.read_text(encoding="utf-8"))

    def test_standard_lr_package_is_locked_and_separate(self):
        for repo in ("dsh-mlp-mnist", "dsh-lenet-mnist"):
            manifest = json.loads(
                (ROOT / repo / "experiment_manifest.json").read_text(encoding="utf-8")
            )
            package = manifest["standard_lr_experiment"]
            self.assertEqual(package["methods"], ["ste", "dsh"])
            self.assertEqual(package["seeds"], list(range(2026, 2036)))
            self.assertEqual(package["epochs"], 500)
            self.assertEqual(package["initial_lr"], 4e-4)
            self.assertEqual(package["lr_scheduler"], "CosineAnnealingLR")
            self.assertEqual(package["min_lr"], 0.0)
            self.assertEqual(package["output_dir"], "outputs/review_protocol_cosine")

            run_script = (ROOT / repo / "scripts" / "run_standard_lr.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn('METHODS="${METHODS:-ste dsh}"', run_script)
            self.assertIn("--surrogates $METHODS", run_script)
            self.assertIn("--lr-scheduler cosine", run_script)
            self.assertIn("outputs/review_protocol_cosine", run_script)
            self.assertNotIn("2036", run_script)
            self.assertTrue((ROOT / repo / "scripts" / "smoke_standard_lr.sh").is_file())
            self.assertTrue((ROOT / repo / "scripts" / "check_standard_lr_status.py").is_file())
            self.assertTrue((ROOT / repo / "scripts" / "archive_standard_lr.sh").is_file())

    def test_standard_lr_cosine_trajectory(self):
        for index, repo in enumerate(("dsh-mlp-mnist", "dsh-lenet-mnist")):
            protocol = load_module(ROOT / repo / "utils" / "protocol.py", f"cosine_{index}")
            parameter = torch.nn.Parameter(torch.tensor(1.0))
            optimizer = torch.optim.Adam([parameter], lr=4e-4)
            scheduler = protocol.build_scheduler(optimizer, "cosine", 500, 0.0)
            used = []
            for _ in range(500):
                used.append(float(optimizer.param_groups[0]["lr"]))
                optimizer.step()
                scheduler.step()
            self.assertAlmostEqual(used[0], 4e-4, places=15)
            self.assertAlmostEqual(used[250], 2e-4, places=15)
            self.assertGreater(used[-1], 0.0)
            self.assertAlmostEqual(float(optimizer.param_groups[0]["lr"]), 0.0, places=15)

    def test_reduced_ablation_controller_definitions(self):
        repo = ROOT / "dsh-lenet-mnist"
        sys.path.insert(0, str(repo))
        try:
            trainer = load_module(repo / "train_one_run.py", "lenet_ablation_trainer")
        finally:
            sys.path.pop(0)
        values = dict(
            flip_ema=0.2,
            flip_last=0.4,
            grad_ema=0.3,
            grad_last=0.1,
            grad_reference=0.6,
            ema_reference=0.5,
        )
        expected = {
            "full": 0.4,
            "flip_only": 0.8,
            "grad_only": 0.5,
            "additive_score": 0.65,
            "no_ema": 0.5,
            "no_reference": 0.56,
            "ema_reference": 0.32,
            "fixed_alpha": 0.4,
        }
        for variant, score in expected.items():
            result = trainer.controller_components(variant, **values)
            self.assertAlmostEqual(result["score"], score, places=12, msg=variant)
        self.assertEqual(trainer.controller_components("no_ema", **values)["flip_source"], "latest")
        self.assertEqual(trainer.controller_components("ema_reference", **values)["reference_source"], "pure_ema_beta_0.99")
        with self.assertRaises(ValueError):
            trainer.controller_components("not_declared", **values)

    def test_reduced_ablation_package_is_locked(self):
        repo = ROOT / "dsh-lenet-mnist"
        manifest = json.loads((repo / "experiment_manifest.json").read_text(encoding="utf-8"))
        package = manifest["reduced_ablation_experiment"]
        self.assertEqual(package["seeds"], list(range(2026, 2031)))
        self.assertEqual(len(package["variants"]), 7)
        self.assertEqual(package["output_dir"], "outputs/review_protocol_ablation")
        script = (repo / "scripts" / "run_ablation.sh").read_text(encoding="utf-8")
        self.assertIn("SEEDS=\"${SEEDS:-2026 2027 2028 2029 2030}\"", script)
        self.assertIn("--out-dir", script)
        trainer_source = (repo / "train_one_run.py").read_text(encoding="utf-8")
        self.assertIn('elif args.dsh_variant == "fixed_alpha":', trainer_source)
        self.assertIn("module.alpha = args.dsh_alpha_init", trainer_source)
        for filename in ("smoke_ablation.sh", "check_ablation_status.py", "archive_ablation.sh"):
            self.assertTrue((repo / "scripts" / filename).is_file())

    def test_ablation_resume_rejects_variant_mismatch(self):
        runner = load_module(ROOT / "dsh-lenet-mnist" / "run_ablation.py", "ablation_runner")
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            rows = [
                {"epoch": 1, "dsh_variant": "flip_only"},
                {"epoch": 2, "dsh_variant": "flip_only"},
            ]
            (run / "epoch_metrics.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            (run / "best_by_validation.pt").write_bytes(b"x")
            (run / "split_manifest.json").write_text("{}", encoding="utf-8")
            (run / "run_manifest.json").write_text(
                json.dumps({"protocol_valid": True, "args": {"epochs": 2, "dsh_variant": "flip_only"}}),
                encoding="utf-8",
            )
            (run / "test_metrics.json").write_text(
                json.dumps({
                    "protocol_valid": True,
                    "test_evaluations": 1,
                    "checkpoint_selected_by": "validation_accuracy",
                    "dsh_variant": "flip_only",
                }),
                encoding="utf-8",
            )
            expected = {"epochs": 2, "dsh_variant": "flip_only"}
            self.assertTrue(runner.is_complete(run, expected, False))
            rows[-1]["dsh_variant"] = "grad_only"
            (run / "epoch_metrics.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            self.assertFalse(runner.is_complete(run, expected, False))

    def test_output_validator_accepts_and_checks_reste_schedule(self):
        validator = load_module(ROOT / "validate_protocol_outputs.py", "reste_validator")
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            args = {
                "epochs": 2,
                "seed": 2026,
                "split_seed": 1729,
                "surrogate": "reste",
                "reste_o_end": 3.0,
                "reste_threshold": 1.5,
                "reste_interval": 0.1,
            }
            manifest = {
                "protocol_valid": True,
                "selection_metric": "validation_accuracy",
                "test_policy": "evaluate selected checkpoint once after training",
                "args": args,
            }
            split = {"split_seed": 1729, "indices_sha256": "same-split"}
            test = {
                "protocol_valid": True,
                "test_evaluations": 1,
                "checkpoint_selected_by": "validation_accuracy",
                "selected_epoch": 2,
                "selected_validation_accuracy": 81.0,
                "selected_validation_loss": 0.8,
                "seed": 2026,
                "split_seed": 1729,
                "surrogate": "reste",
            }
            orders = [1.0, 1.0 + (1.0 - math.cos(math.pi / 4.0)) * 2.0]
            rows = []
            for epoch, order in enumerate(orders, 1):
                rows.append({
                    "epoch": epoch,
                    "seed": 2026,
                    "split_seed": 1729,
                    "surrogate": "reste",
                    "reste_order": order,
                    "lr_used": 1e-4,
                    "lr_next": 1e-4,
                    "train": {"loss": 1.0},
                    "validation": {"accuracy": 80.0 + epoch / 2, "loss": 1.0 - epoch / 10},
                    "selected_as_best": True,
                    "layers": {"fc": {"surrogate": "reste", "reste_order": order, "reste_threshold": 1.5, "reste_interval": 0.1}},
                })
            (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (run / "split_manifest.json").write_text(json.dumps(split), encoding="utf-8")
            (run / "test_metrics.json").write_text(json.dumps(test), encoding="utf-8")
            (run / "epoch_metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            (run / "best_by_validation.pt").write_bytes(b"placeholder")
            _, errors = validator.audit_run(run, include_invalid=False)
            self.assertEqual(errors, [])
            rows[1]["reste_order"] += 0.1
            (run / "epoch_metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            _, errors = validator.audit_run(run, include_invalid=False)
            self.assertIn("ReSTE order trajectory does not match the official cosine schedule", errors)


if __name__ == "__main__":
    unittest.main()
