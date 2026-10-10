import copy
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import torch

from experiment_config import ExperimentConfigError
from model import GPT, GPTConfig
from model_config import ARCHITECTURE_KEYS, load_model_spec, resolve_baseline


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / 'models' / 'pollock-150m.json'


class ModelSpecTests(unittest.TestCase):
    def setUp(self):
        self.definition = json.loads(SPEC.read_text())

    def load(self, definition):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            path.write_text(json.dumps(definition))
            return load_model_spec(path)

    def test_shipped_spec_builds_the_parameter_budget(self):
        loaded = load_model_spec(SPEC)
        arch = loaded['overrides']
        with torch.device('meta'):
            model = GPT(GPTConfig(**{
                key: arch[key]
                for key in arch
                if key != 'max_model_params'
            }))
        self.assertEqual(
            model.validate_num_params(arch['max_model_params']), 148_677_184
        )

    def test_baseline_resolves_architecture_from_spec(self):
        baseline = resolve_baseline(ROOT / 'config' / 'train_pollock.py')
        loaded = load_model_spec(SPEC)
        for key, value in loaded['overrides'].items():
            self.assertEqual(baseline[key], value)
        self.assertEqual(baseline['model_spec_sha256'], loaded['sha256'])

    def test_rejects_missing_and_unknown_architecture_keys(self):
        missing = copy.deepcopy(self.definition)
        del missing['architecture']['n_layer']
        with self.assertRaises(ExperimentConfigError):
            self.load(missing)
        unknown = copy.deepcopy(self.definition)
        unknown['architecture']['n_layers'] = 32
        with self.assertRaises(ExperimentConfigError):
            self.load(unknown)
        self.assertEqual(set(self.definition['architecture']), ARCHITECTURE_KEYS)

    def test_rejects_inconsistent_head_geometry(self):
        cases = (
            {'n_embd': 577},  # not divisible by n_head
            {'n_kv_head': 2},  # n_head not divisible by n_kv_head
            {'n_embd': 567},  # odd head dimension breaks RoPE
        )
        for change in cases:
            broken = copy.deepcopy(self.definition)
            broken['architecture'].update(change)
            with self.subTest(change=change):
                with self.assertRaises(ExperimentConfigError):
                    self.load(broken)

    def test_configurator_applies_model_before_experiment(self):
        script = textwrap.dedent("""
            import sys
            sys.argv = ['x', '--model_spec=models/pollock-150m.json']
            model_spec = ''
            model_spec_name = ''
            model_spec_sha256 = ''
            block_size = 1
            vocab_size = 0
            n_layer = 1
            n_head = 1
            n_kv_head = 0
            n_embd = 1
            n_inner = 0
            mlp_variant = 'gelu'
            rope_theta = 1.0
            bias = True
            dropout = 0.5
            max_model_params = 0
            exec(open('configurator.py').read())
            print(block_size, n_layer, n_kv_head, model_spec_name)
        """)
        result = subprocess.run(
            [sys.executable, '-c', script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('2048 32 3 pollock-150m', result.stdout.splitlines()[-1])


if __name__ == '__main__':
    unittest.main()
