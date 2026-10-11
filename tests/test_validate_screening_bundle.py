import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.validate_screening_bundle import verify_bundle

REPO = Path(__file__).resolve().parents[1]
TOKENIZER = REPO / 'tokenizer/gollem-v5-49152-v2/tokenizer.json'
DATA_DIR = 'data/tiny_screen'
EXPERIMENT = 'experiments/tiny-screen.json'
OTHER_EXPERIMENT = 'experiments/other.json'
PLAN = 'plan.json'
CONFIG = 'config.py'
REVISION = 'rev1'
REPO_ID = 'org/tiny-corpus'
SOURCE_PATH = 'tokenizer/source.json'
SOURCE_REVISION = 'tokrev1'
# The real model spec has block_size 2048: one 2048-target update, two updates.
TARGETS_PER_UPDATE = 2048
UPDATES = 2
TARGET_TOKENS = TARGETS_PER_UPDATE * UPDATES


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def write_bundle(root):
    """Write a minimal self-consistent screening bundle, plan, experiment and config."""
    data_dir = root / DATA_DIR
    (data_dir / 'tokenizer').mkdir(parents=True)
    train = np.arange(TARGET_TOKENS + 1, dtype='<u2') % 1000
    val = np.arange(16, dtype='<u2')
    train.tofile(data_dir / 'train.bin')
    val.tofile(data_dir / 'val.bin')
    tokenizer = data_dir / 'tokenizer/tokenizer.json'
    shutil.copyfile(TOKENIZER, tokenizer)
    train_sha = sha256(data_dir / 'train.bin')
    val_sha = sha256(data_dir / 'val.bin')
    tokenizer_sha = sha256(tokenizer)

    tokenizer_source = {
        'tokenizer_source_path': SOURCE_PATH,
        'tokenizer_source_revision': SOURCE_REVISION,
        'tokenizer_source_sha256': tokenizer_sha,
    }
    write_json(data_dir / 'manifest.json', {
        'dataset_repo_id': REPO_ID,
        'dataset_revision': REVISION,
        'prepared_tokenizer_sha256': tokenizer_sha,
        'schema_version': 1,
        'train_bin_sha256': train_sha,
        'train_token_count': len(train),
        'val_bin_sha256': val_sha,
        'val_token_count': len(val),
        **tokenizer_source,
    })
    write_json(data_dir / 'assets_manifest.json', {
        'dataset_repo_id': REPO_ID,
        'dataset_revision': REVISION,
        'prepared_tokenizer_sha256': tokenizer_sha,
        'schema_version': 1,
        **tokenizer_source,
    })
    write_json(root / PLAN, {
        'schema_version': 1,
        'name': 'tiny-screen',
        'vocab_size': 49152,
        'dataset': {'repo_id': REPO_ID, 'revision': REVISION},
        'arms': [{
            'name': 'tiny',
            'dataset_name': 'tiny_screen',
            'experiment': EXPERIMENT,
            'tokenizer': {
                'artifact_path': f'{DATA_DIR}/tokenizer/tokenizer.json',
                'repo_path': DATA_DIR,
                'sha256': tokenizer_sha,
                'source_path': SOURCE_PATH,
                'source_revision': SOURCE_REVISION,
            },
        }],
        'training': {
            'target_tokens': TARGET_TOKENS,
            'targets_per_update': TARGETS_PER_UPDATE,
            'updates': UPDATES,
        },
    })
    experiment = {
        'schema_version': 2,
        'name': 'tiny-screen',
        'batch': {
            'expected_world_size': 1,
            'micro_batch_size_per_rank': 1,
            'targets_per_update': TARGETS_PER_UPDATE,
        },
        'optimizer': {
            'muon': {
                'learning_rate': 0.01,
                'min_learning_rate': 0.0,
                'weight_decay': 0.1,
                'momentum': {'start': 0.95, 'end': 0.95, 'warmup_targets': 0},
            },
            'adamw': {
                'learning_rate': 0.0003,
                'min_learning_rate': 0.0,
                'weight_decay': 0.01,
                'betas': [0.9, 0.95],
            },
            'gradient_clip': 1.0,
        },
        'schedule': {
            'type': 'cosine',
            'warmup_targets': 0,
            'decay_horizon_targets': TARGET_TOKENS,
            'decay_fraction': None,
        },
        'run': {'target_tokens': TARGET_TOKENS, 'checkpoint_keep': 1},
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
    write_json(root / EXPERIMENT, experiment)
    # A non-arm experiment: two GPUs and twice the budget, so every arm-only check would fail.
    other = json.loads(json.dumps(experiment))
    other['batch'].update(expected_world_size=2, targets_per_update=2 * TARGETS_PER_UPDATE)
    other['schedule']['decay_horizon_targets'] = 2 * TARGET_TOKENS
    other['run']['target_tokens'] = 2 * TARGET_TOKENS
    write_json(root / OTHER_EXPERIMENT, other)
    config = {
        'eval_interval': 2,
        'log_interval': 2,
        'dataset': 'tiny_screen',
        'data_dir': DATA_DIR,
        'tokenizer_file': 'tokenizer/tokenizer.json',
        'corpus_plan': PLAN,
        'corpus_manifest': 'manifest.json',
        'dataset_revision': REVISION,
        'expected_train_tokens': len(train),
        'expected_val_tokens': len(val),
        'expected_train_sha256': train_sha,
        'expected_val_sha256': val_sha,
        'expected_tokenizer_sha256': tokenizer_sha,
        'train_passes': 1,
        'model_spec': 'models/pollock-150m.json',
        'batch_size': 1,
        'gradient_accumulation_steps': 1,
    }
    (root / CONFIG).write_text(
        ''.join(f'{key} = {value!r}\n' for key, value in config.items()),
        encoding='utf-8',
    )


def verify(root, experiment_path=EXPERIMENT):
    return verify_bundle(
        root, config_path=Path(CONFIG), experiment_path=Path(experiment_path), plan_path=Path(PLAN)
    )


class ValidateScreeningBundleTests(unittest.TestCase):
    def test_plan_arm_experiment_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_bundle(root)
            result = verify(root)
        self.assertEqual(result['status'], 'pass')
        self.assertTrue(result['screen_arm'])
        self.assertEqual(result['training']['target_tokens'], TARGET_TOKENS)
        self.assertEqual(result['dataset']['train_tokens'], TARGET_TOKENS + 1)

    def test_tampered_train_bin_fails_for_every_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_bundle(root)
            train_path = root / DATA_DIR / 'train.bin'
            data = bytearray(train_path.read_bytes())
            data[0] ^= 0xFF
            train_path.write_bytes(bytes(data))
            for experiment_path in (EXPERIMENT, OTHER_EXPERIMENT):
                with self.subTest(experiment_path):
                    with self.assertRaisesRegex(ValueError, r'SHA-256 mismatch for .*train\.bin'):
                        verify(root, experiment_path)

    def test_non_arm_experiment_skips_plan_conformance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_bundle(root)
            result = verify(root, OTHER_EXPERIMENT)
        self.assertEqual(result['status'], 'pass')
        self.assertFalse(result['screen_arm'])
        self.assertEqual(result['training']['expected_world_size'], 2)
        self.assertEqual(result['training']['target_tokens'], 2 * TARGET_TOKENS)

    def test_plan_arm_must_match_plan_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_bundle(root)
            plan = json.loads((root / PLAN).read_text(encoding='utf-8'))
            plan['training'].update(target_tokens=3 * TARGETS_PER_UPDATE, updates=3)
            write_json(root / PLAN, plan)
            with self.assertRaisesRegex(ValueError, 'experiment target does not match corpus plan'):
                verify(root)


if __name__ == '__main__':
    unittest.main()
