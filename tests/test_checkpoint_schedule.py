import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def experiment_definition(checkpoint):
    return {
        'schema_version': 3,
        'name': 'tiny-schedule',
        'batch': {
            'expected_world_size': 1,
            'micro_batch_size_per_rank': 2,
            'targets_per_update': 32,
        },
        'optimizer': {
            'muon': {
                'learning_rate': 0.0,
                'min_learning_rate': 0.0,
                'weight_decay': 0.01,
                'momentum': {'start': 0.85, 'end': 0.95, 'warmup_targets': 64},
            },
            'adamw': {
                'learning_rate': 0.0,
                'min_learning_rate': 0.0,
                'weight_decay': 0.01,
                'betas': [0.9, 0.95],
            },
            'gradient_clip': 1.0,
        },
        'schedule': {
            'type': 'cosine',
            'warmup_targets': 32,
            'decay_horizon_targets': 512,
            'decay_fraction': None,
        },
        'run': {'target_tokens': 160},
        'checkpoint': checkpoint,
        'initialization': {
            'source': 'scratch',
            'checkpoint': None,
            'seed': 1337,
            'distribution': 'normal',
            'std': 0.02,
            'residual_scaling': 'gpt2',
            'zero_output_projections': [],
        },
    }


class CheckpointScheduleTests(unittest.TestCase):
    def run_train(self, root, *extra):
        result = subprocess.run(
            [
                sys.executable,
                'train.py',
                str(root / 'smoke_config.py'),
                f"--experiment={root / 'experiment.json'}",
                f"--out_dir={root / 'out'}",
                *extra,
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=90,
        )
        return result

    def test_interval_keep_and_resume_from_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / 'data'
            data_dir.mkdir()
            tokens = (np.arange(257) % 64).astype('<u2')
            tokens.tofile(data_dir / 'train.bin')
            tokens[:129].tofile(data_dir / 'val.bin')
            (root / 'smoke_config.py').write_text(textwrap.dedent(f"""
                eval_interval = 1000
                eval_iters = 2
                eval_full_val = True
                eval_train_shuffle = True
                log_interval = 20
                init_from = 'scratch'
                tracking_backend = 'none'
                data_dir = {str(data_dir)!r}
                data_sampling = 'sequential'
                train_passes = 2
                gradient_accumulation_steps = 2
                batch_size = 2
                block_size = 8
                n_layer = 1
                n_head = 2
                n_kv_head = 1
                n_embd = 16
                n_inner = 48
                mlp_variant = 'swiglu'
                vocab_size = 64
                max_model_params = 100000
                max_iters = 5
                lr_decay_iters = -1
                warmup_iters = 1
                learning_rate = 0.0
                min_lr = 0.0
                muon_learning_rate = 0.0
                muon_min_lr = 0.0
                compile = False
                device = 'cpu'
                dtype = 'float32'
            """), encoding='utf-8')
            (root / 'experiment.json').write_text(json.dumps(experiment_definition(
                {'interval_targets': 64, 'keep': 2, 'save_best': False}
            )))

            result = self.run_train(root)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            out = root / 'out'
            names = sorted(path.name for path in out.glob('ckpt-*.pt'))
            # Interval 2 updates: boundaries at 2 and 4, plus the forced final save at 5;
            # keep=2 rotates step 2 away and save_best=False writes no best alias.
            self.assertEqual(
                names,
                ['ckpt-latest.pt', 'ckpt-step-00000004.pt', 'ckpt-step-00000005.pt'],
            )

            snapshot = out / 'ckpt-step-00000004.pt'
            saved = torch.load(snapshot, map_location='cpu', weights_only=False)
            self.assertEqual(saved['iter_num'], 4)

            resumed = self.run_train(
                root, '--init_from=resume', f'--resume_from={snapshot}'
            )
            self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
            self.assertIn(f'Resuming training from {snapshot}', resumed.stdout)
            final = torch.load(out / 'ckpt-latest.pt', map_location='cpu', weights_only=False)
            self.assertEqual(final['iter_num'], 5)

            rejected = self.run_train(root, f'--resume_from={snapshot}')
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('resume_from requires init_from', rejected.stderr)


if __name__ == '__main__':
    unittest.main()
