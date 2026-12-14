import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from extensions import validate_protocol_outputs as validator
from primary.resume import completed_runs, expected_args


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = 'dsh-mlp-mnist'
        self.args = SimpleNamespace(
            seeds=[2026], smoke=False, epochs=2, batch_size=64, eval_batch_size=128,
            num_workers=2, split_seed=1729, val_size=5000, lr=0.0004, weight_decay=0.,
            lr_scheduler='constant', min_lr=0., dsh_alpha_init=0.03, dsh_eta=0.002,
            dsh_ema_decay=0.9, dsh_last_eta_mult=0.7, no_cuda=False, overwrite=False,
            summary_only=False, restart_incomplete=True)
        self.ste = self.make_run('ste')
        self.dsh = self.make_run('dsh')

    def make_run(self, method, seed=2026, folder=None):
        run = self.root / (folder or method) / f'seed_{seed}'
        run.mkdir(parents=True)
        args = expected_args(self.args, self.model, seed, method)
        identity = dict(seed=seed, split_seed=1729, surrogate=method)
        files = {
            'run_manifest.json': dict(args=args, protocol_valid=True, selection_metric='validation_accuracy',
                                      test_policy='evaluate selected checkpoint once after training'),
            'split_manifest.json': dict(split_seed=1729, indices_sha256='split'),
            'test_metrics.json': dict(**identity, protocol_valid=True, selected_epoch=1,
                                      test=dict(accuracy=80., samples=10000),
                                      selected_validation_accuracy=80., selected_validation_loss=0.5,
                                      checkpoint_selected_by='validation_accuracy', test_evaluations=1),
        }
        for name, record in files.items():
            (run / name).write_text(json.dumps(record), encoding='utf-8')
        (run / 'best_by_validation.pt').write_bytes(b'fixture')
        rows = [dict(**identity, epoch=i, lr_used=args['lr'], lr_next=args['lr'], train={}, layers={},
                     selected_as_best=i == 1, validation=dict(accuracy=80., loss=0.5)) for i in (1, 2)]
        (run / 'epoch_metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        return run

    def audit(self, *args):
        output = io.StringIO()
        with patch.object(sys, 'argv', ['audit', '--experiment-dir', str(self.root), *args]), \
                contextlib.redirect_stdout(output):
            code = validator.main()
        return code, output.getvalue()

    def test_missing_both_methods(self):
        self.assertEqual(self.audit()[0], 1)
        self.assertIn('missing seeds [2027]', self.audit('--seeds', '2026', '2027')[1])
        self.assertEqual(self.audit('--seeds', '2026')[0], 0)

    def test_duplicate_method(self):
        self.make_run('ste', folder='backup')
        self.assertIn('duplicate run', self.audit('--seeds', '2026')[1])

    def test_complete_primary_and_missing_method(self):
        for seed in range(2027, 2046):
            self.make_run('ste', seed)
            if seed != 2045:
                self.make_run('dsh', seed)
        self.assertIn('missing required methods', self.audit()[1])
        self.make_run('dsh', 2045)
        self.assertEqual(self.audit()[0], 0)

    def test_resume_preserves_mismatched_result(self):
        self.assertEqual(completed_runs(self.root, self.args, self.model), {self.ste, self.dsh})
        self.args.lr *= 2
        with self.assertRaisesRegex(RuntimeError, 'lr'):
            completed_runs(self.root, self.args, self.model)
        self.assertTrue((self.ste / 'test_metrics.json').exists())

    def test_incomplete_seed_only(self):
        (self.ste / 'test_metrics.json').unlink()
        self.assertEqual(completed_runs(self.root, self.args, self.model), {self.dsh})
        self.assertEqual(self.audit('--seeds', '2026')[0], 1)

    def test_invalid_history_is_not_reused(self):
        path = self.ste / 'epoch_metrics.jsonl'
        rows = path.read_text().splitlines()
        path.write_text(rows[1] + '\n' + rows[1] + '\n')
        with self.assertRaisesRegex(RuntimeError, 'epoch sequence'):
            completed_runs(self.root, self.args, self.model)

    def test_wrong_seed_in_epoch(self):
        path = self.ste / 'epoch_metrics.jsonl'
        path.write_text(path.read_text().replace('2026', '2027'))
        self.assertIn('epoch identity mismatch', self.audit('--seeds', '2026')[1])

    def test_invalid_protocol_flag(self):
        path = self.dsh / 'run_manifest.json'
        data = json.loads(path.read_text())
        data['protocol_valid'] = False
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(RuntimeError, 'protocol_valid'):
            completed_runs(self.root, self.args, self.model)

    def test_reject_control_as_baseline(self):
        path = self.dsh / 'run_manifest.json'
        data = json.loads(path.read_text())
        data['experiment_mode'] = 'openloop'
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(RuntimeError, 'Control run'):
            completed_runs(self.root, self.args, self.model)
