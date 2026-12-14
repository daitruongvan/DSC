from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from protocol import ROOT, linear_boundary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mlp', 'lenet'], required=True)
    parser.add_argument('--kind', choices=['identity', 'fixed', 'linear'], required=True)
    adapter, remaining = parser.parse_known_args()
    source = ROOT / 'extensions' / f'dsh-{adapter.model}-mnist'
    sys.path.insert(0, str(source))
    module_spec = importlib.util.spec_from_file_location('canonical_trainer', source / 'train_one_run.py')
    trainer = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(trainer)
    sys.argv = [str(source / 'train_one_run.py'), *remaining]
    original_train = trainer.train_epoch
    epoch = 0

    def train(model, loader, optimizer, criterion, device, args):
        nonlocal epoch
        epoch += 1
        modules = dict(trainer.binary_layers(model))
        if args.dsh_eta != 0 or args.surrogate != 'dsh':
            raise ValueError('Round 3 fixed schedules require DSH weight masks with eta=0.')
        alpha_before = linear_boundary(epoch - 1, args.epochs) if adapter.kind == 'linear' else args.dsh_alpha_init
        for name in ('fc1', 'fc2'):
            modules[name].alpha = alpha_before
        result = original_train(model, loader, optimizer, criterion, device, args)
        alpha_after = linear_boundary(epoch, args.epochs) if adapter.kind == 'linear' else alpha_before
        for name in ('fc1', 'fc2'):
            modules[name].alpha = alpha_after
            result[2][name].update(alpha_before=alpha_before, alpha_after=alpha_after,
                                    feedback_used=False, update_rule=adapter.kind)
        return result

    trainer.train_epoch = train
    trainer.main()


if __name__ == '__main__':
    main()
