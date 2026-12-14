from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mlp', 'lenet', 'resnet18'], required=True)
    parser.add_argument('--mode', choices=['dsc', 'openloop', 'overhead'], required=True)
    parser.add_argument('--schedule-file', type=Path)
    adapter, remaining = parser.parse_known_args()
    folder = {'mlp': 'dsh-mlp-mnist', 'lenet': 'dsh-lenet-mnist', 'resnet18': 'dsh-resnet18-cifar10'}[adapter.model]
    source_root = ROOT / 'primary' / folder
    sys.path.insert(0, str(source_root))
    spec = importlib.util.spec_from_file_location('canonical_trainer', source_root / 'train_one_run.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    sys.argv = [str(source_root / 'train_one_run.py'), *remaining]
    targets = {'fc'} if adapter.model == 'resnet18' else {'fc1', 'fc2'}
    original_train = trainer.train_epoch
    original_layers = trainer.binary_layers
    original_parse = trainer.parse_args
    original_write = trainer.write_json
    schedule = None
    schedule_hash = None
    if adapter.mode == 'openloop':
        if not adapter.schedule_file:
            parser.error('--schedule-file is required for openloop')
        schedule_path = adapter.schedule_file
        schedule_hash = hashlib.sha256(schedule_path.read_bytes()).hexdigest()
        schedule = json.loads(schedule_path.read_text())
        if len(schedule['boundaries']) != 501 or set(schedule['donor_seeds']) & set(schedule['evaluation_seeds']):
            raise ValueError('Invalid frozen schedule.')

    def parse():
        args = original_parse()
        args.experiment_mode = adapter.mode
        args.canonical_model = adapter.model
        args.schedule_sha256 = schedule_hash
        args.overhead_warmup_epochs = 1 if adapter.mode == 'overhead' else 0
        return args

    def write(path, payload):
        if path.name in {'run_manifest.json', 'test_metrics.json'}:
            payload['experiment_mode'] = adapter.mode
            payload['schedule_sha256'] = schedule_hash
        return original_write(path, payload)

    trainer.parse_args = parse
    trainer.write_json = write
    epoch = 0
    measurements = []
    if adapter.mode == 'overhead':
        from models import binarized_modules as binary_module
        if hasattr(binary_module, '_BinaryLayerMixin'):
            mixin = binary_module._BinaryLayerMixin
            original_flip = mixin._update_flip_ema
            mixin.enable_detailed_flip_tracking = lambda self: None

            def update_flip(self):
                if getattr(self, '_measure_controller', False):
                    original_flip(self)

            mixin._update_flip_ema = update_flip
        else:
            linear = binary_module.BinarizeLinearXNOR
            original_forward = linear.forward
            linear.enable_detailed_flip_tracking = lambda self: None

            def forward(self, inputs):
                if not self.training or getattr(self, '_measure_controller', False):
                    return original_forward(self, inputs)
                self.training = False
                try:
                    return original_forward(self, inputs)
                finally:
                    self.training = True

            linear.forward = forward
        original_scheduler = trainer.build_scheduler
        trainer.build_scheduler = lambda optimizer, kind, epochs, min_lr: original_scheduler(optimizer, kind, 500, min_lr)

    def train(model, loader, optimizer, criterion, device, args):
        nonlocal epoch
        epoch += 1
        modules = dict(original_layers(model))
        if schedule is not None:
            for name in targets:
                modules[name].alpha = schedule['boundaries'][epoch - 1][name]
        if adapter.mode == 'overhead':
            if device.type != 'cuda':
                raise RuntimeError('Overhead measurement requires a CUDA GPU.')
            for name, module in modules.items():
                module._measure_controller = args.surrogate == 'dsh' and name in targets
            trainer.binary_layers = lambda model: [(n, m) for n, m in original_layers(model) if args.surrogate == 'dsh' and n in targets]
            trainer.torch.cuda.synchronize(device)
            trainer.torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()) if adapter.mode == 'overhead' else contextlib.nullcontext():
                result = original_train(model, loader, optimizer, criterion, device, args)
        finally:
            trainer.binary_layers = original_layers
        if adapter.mode == 'overhead':
            trainer.torch.cuda.synchronize(device)
            seconds = time.perf_counter() - start
            if epoch > 1:
                measurements.append({'epoch': epoch, 'seconds': seconds, 'peak_allocated_bytes': trainer.torch.cuda.max_memory_allocated(device), 'peak_reserved_bytes': trainer.torch.cuda.max_memory_reserved(device)})
            original_write(args.run_dir / 'overhead_metrics.json', {'model': adapter.model, 'surrogate': args.surrogate, 'gpu': trainer.torch.cuda.get_device_name(device), 'torch': trainer.torch.__version__, 'warmup_epochs': 1, 'measured_epochs': len(measurements), 'measurement_scope': 'Training epoch including data loading, forward, backward, optimizer step and epoch controller update. Excludes validation, checkpoint and file writes. Detailed flip counters disabled for both methods. STE skips unused controller monitoring; DSC monitors target layers only. Scheduler horizon remains 500.', 'epochs': measurements})
        if schedule is not None:
            for name in targets:
                modules[name].alpha = schedule['boundaries'][epoch][name]
                result[2][name].update({'alpha_after': modules[name].alpha, 'update_rule': 'frozen_open_loop', 'feedback_used': False})
        return result

    trainer.train_epoch = train
    trainer.main()


if __name__ == '__main__':
    main()
