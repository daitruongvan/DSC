import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASH = os.getenv('DSC_BASH') or (shutil.which('bash') if os.name == 'posix' else None)


class EntryPointTests(unittest.TestCase):
    def test_resnet_trainers_import_without_external_modules(self):
        for group in ('primary', 'extensions'):
            with self.subTest(group=group):
                trainer = ROOT / group / 'dsh-resnet18-cifar10' / 'train_one_run.py'
                env = os.environ.copy()
                env.pop('PYTHONPATH', None)
                result = subprocess.run([sys.executable, '-B', str(trainer), '--help'],
                                        cwd=trainer.parent, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--surrogate', result.stdout)

    def test_round3_files_present(self):
        for name in ('fixed_alpha', 'linear', 'queue'):
            self.assertTrue((ROOT / f'run_round3_{name}.sh').is_file())
        for path in ('scripts/round3.sh', 'controls/run.py', 'controls/window_adapter.py'):
            self.assertTrue((ROOT / path).is_file(), path)

    @unittest.skipUnless(BASH, 'requires Bash (set DSC_BASH on Windows)')
    def test_round3_plans(self):
        def plan(name, **settings):
            env = {k: v for k, v in os.environ.items()
                   if k not in ('MODEL', 'ALPHAS', 'SEEDS', 'WORKERS')}
            env.update(settings, PYTHON_BIN=sys.executable)
            return subprocess.run([BASH, (ROOT / f'run_round3_{name}.sh').as_posix(), '--dry-run'],
                                  cwd=ROOT / 'scripts', env=env, capture_output=True, text=True)

        for model in ('mlp', 'lenet'):
            result = plan('queue', MODEL=model)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [r.split() for r in result.stdout.splitlines()]
            self.assertEqual([r[1] for r in rows], ['fixed'] * 40 + ['linear'] * 10)
            self.assertEqual([int(r[-6]) for r in rows], list(range(2026, 2036)) * 5)
            self.assertEqual([float(r[-2]) for r in rows],
                             [a for a in (0.1, 0.2, 0.3, 0.5, 0.03) for _ in range(10)])
        check = plan('fixed_alpha', MODEL='mlp', ALPHAS='1.0', SEEDS='2026')
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertEqual(len(check.stdout.splitlines()), 1)
        self.assertIn('mlp identity ', check.stdout)
        self.assertIn('2026 500 dsh 0.0 1.0', check.stdout)
        self.assertNotEqual(plan('queue', SEEDS='2026').returncode, 0)
        self.assertNotEqual(plan('linear', MODEL='resnet18').returncode, 0)
