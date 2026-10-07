import copy
import json
import tempfile
import unittest
from pathlib import Path

from experiment_config import (
    ExperimentConfigError,
    learning_rate_at_step,
    load_experiment,
    momentum_at_step,
)
from model_config import resolve_baseline

ROOT = Path(__file__).resolve().parents[1]


class ExperimentConfigTests(unittest.TestCase):
    def setUp(self):
        self.baseline = resolve_baseline(ROOT / 'config/train_pollock.py')
        self.definition = json.loads(
            (ROOT / 'experiments/pretrain-500m-screen.json').read_text()
        )

    def load_definition(self, definition):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'experiment.json'
            path.write_text(json.dumps(definition))
            return load_experiment(path, self.baseline)

    def load_text(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'experiment.json'
            path.write_text(text)
            return load_experiment(path, self.baseline)

    def version_two_definition(self):
        return copy.deepcopy(self.definition)

    def test_resolves_token_based_batch_and_horizons(self):
        experiment = self.load_definition(self.definition)
        resolved = experiment['overrides']
        self.assertEqual(resolved['expected_world_size'], 1)
        self.assertEqual(resolved['gradient_accumulation_steps'], 40)
        self.assertEqual(resolved['max_iters'], 1_017)
        self.assertEqual(resolved['warmup_iters'], 100)
        self.assertEqual(resolved['lr_decay_iters'], 1_016)
        self.assertEqual(resolved['eval_interval'], 250)
        self.assertEqual(resolved['log_interval'], 10)
        self.assertEqual(resolved['out_dir'], 'out-500m-screen')

    def version_three_definition(self, **checkpoint):
        definition = copy.deepcopy(self.definition)
        definition['schema_version'] = 3
        definition['run'].pop('checkpoint_keep')
        definition['checkpoint'] = {
            'interval_targets': 491_520 * 50,
            'keep': 4,
            'save_best': False,
            **checkpoint,
        }
        return definition

    def test_version_three_resolves_checkpoint_schedule(self):
        resolved = self.load_definition(self.version_three_definition())['overrides']
        self.assertEqual(resolved['checkpoint_interval'], 50)
        self.assertEqual(resolved['checkpoint_keep'], 4)
        self.assertFalse(resolved['checkpoint_best'])
        coupled = self.load_definition(
            self.version_three_definition(interval_targets=0, save_best=True)
        )['overrides']
        self.assertEqual(coupled['checkpoint_interval'], 0)
        self.assertTrue(coupled['checkpoint_best'])

    def test_older_schemas_keep_evaluation_coupled_checkpoints(self):
        resolved = self.load_definition(self.definition)['overrides']
        self.assertEqual(resolved['checkpoint_interval'], 0)
        self.assertTrue(resolved['checkpoint_best'])

    def test_version_three_rejects_invalid_checkpoint_blocks(self):
        missing = self.version_three_definition()
        del missing['checkpoint']
        with self.assertRaisesRegex(ExperimentConfigError, 'missing'):
            self.load_definition(missing)
        legacy = copy.deepcopy(self.definition)
        legacy['checkpoint'] = {'interval_targets': 0, 'keep': 1, 'save_best': True}
        with self.assertRaisesRegex(ExperimentConfigError, 'unknown'):
            self.load_definition(legacy)
        for bad in (
            {'interval_targets': 491_521},
            {'interval_targets': -491_520},
            {'keep': -1},
            {'save_best': 1},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ExperimentConfigError):
                    self.load_definition(self.version_three_definition(**bad))

    def test_active_repository_experiment_resolves(self):
        path = ROOT / 'experiments/pretrain-500m-screen.json'
        self.assertEqual(load_experiment(path, self.baseline)['path'], str(path))

    def test_rejects_unknown_fields(self):
        definition = copy.deepcopy(self.definition)
        definition['optimizer']['muon']['typo'] = 1
        with self.assertRaisesRegex(ExperimentConfigError, 'unknown'):
            self.load_definition(definition)

    def test_rejects_duplicate_fields(self):
        text = json.dumps(self.definition).replace(
            '"schema_version": 2',
            '"schema_version": 2, "schema_version": 2',
            1,
        )
        with self.assertRaisesRegex(ExperimentConfigError, 'duplicate JSON key'):
            self.load_text(text)

    def test_rejects_non_finite_numbers(self):
        definition = copy.deepcopy(self.definition)
        definition['optimizer']['muon']['learning_rate'] = float('nan')
        with self.assertRaisesRegex(ExperimentConfigError, 'invalid JSON number'):
            self.load_definition(definition)

    def test_rejects_boolean_schema_version(self):
        definition = copy.deepcopy(self.definition)
        definition['schema_version'] = True
        with self.assertRaisesRegex(ExperimentConfigError, 'must be an integer'):
            self.load_definition(definition)

    def test_rejects_non_integral_global_batch(self):
        definition = copy.deepcopy(self.definition)
        definition['batch']['targets_per_update'] = 491_521
        with self.assertRaisesRegex(ExperimentConfigError, 'divisible'):
            self.load_definition(definition)

    def test_rejects_accumulation_incompatible_with_world_size(self):
        definition = copy.deepcopy(self.definition)
        definition['batch']['expected_world_size'] = 3
        with self.assertRaisesRegex(ExperimentConfigError, 'expected_world_size'):
            self.load_definition(definition)

    def test_rejects_non_integral_run_horizon(self):
        definition = copy.deepcopy(self.definition)
        definition['run']['target_tokens'] += 1
        with self.assertRaisesRegex(ExperimentConfigError, 'not divisible'):
            self.load_definition(definition)

    def test_learning_rate_schedules(self):
        self.assertAlmostEqual(
            learning_rate_at_step(0, 1.0, 0.1, 3, 10, 'cosine'),
            0.25,
        )
        self.assertEqual(
            learning_rate_at_step(3, 1.0, 0.1, 3, 10, 'constant'),
            1.0,
        )
        self.assertAlmostEqual(
            learning_rate_at_step(6, 1.0, 0.1, 2, 10, 'linear'),
            0.55,
        )
        self.assertAlmostEqual(
            learning_rate_at_step(10, 1.0, 0.1, 2, 10, 'cosine'),
            0.1,
        )
        self.assertEqual(
            learning_rate_at_step(11, 1.0, 0.1, 2, 10, 'cosine'),
            0.1,
        )
        self.assertEqual(
            learning_rate_at_step(80, 1.0, 0.0, 10, 100, 'wsd', 0.2),
            1.0,
        )
        self.assertAlmostEqual(
            learning_rate_at_step(90, 1.0, 0.0, 10, 100, 'wsd', 0.2),
            0.5,
        )
        self.assertEqual(
            learning_rate_at_step(100, 1.0, 0.0, 10, 100, 'wsd', 0.2),
            0.0,
        )

    def test_version_two_resolves_ablation_controls(self):
        definition = self.version_two_definition()
        definition['optimizer']['muon']['momentum'] = {
            'start': 0.85,
            'end': 0.95,
            'warmup_targets': 4_915_200,
        }
        definition['schedule']['type'] = 'wsd'
        definition['schedule']['decay_fraction'] = 0.1
        definition['initialization']['zero_output_projections'] = ['attention']
        experiment = self.load_definition(definition)
        resolved = experiment['overrides']
        self.assertEqual(resolved['muon_momentum_start'], 0.85)
        self.assertEqual(resolved['muon_momentum'], 0.95)
        self.assertEqual(resolved['muon_momentum_warmup_iters'], 10)
        self.assertEqual(resolved['lr_decay_fraction'], 0.1)
        self.assertTrue(resolved['init_zero_attention_output'])
        self.assertFalse(resolved['init_zero_mlp_output'])
        self.assertEqual(resolved['checkpoint_keep'], 1)

    def test_active_screen_exercises_all_runtime_controls(self):
        experiment = load_experiment(
            ROOT / 'experiments/pretrain-500m-screen.json',
            self.baseline,
        )
        resolved = experiment['overrides']
        self.assertEqual(resolved['max_iters'], 1_017)
        self.assertEqual(resolved['lr_schedule'], 'wsd')
        self.assertEqual(resolved['lr_decay_fraction'], 0.2)
        self.assertEqual(resolved['muon_momentum_start'], 0.85)
        self.assertEqual(resolved['muon_momentum'], 0.95)
        self.assertEqual(resolved['muon_momentum_warmup_iters'], 300)
        self.assertTrue(resolved['init_zero_attention_output'])
        self.assertTrue(resolved['init_zero_mlp_output'])
        self.assertEqual(resolved['checkpoint_keep'], 1)

    def test_version_two_rejects_invalid_conditional_fields(self):
        definition = self.version_two_definition()
        definition['schedule']['type'] = 'cosine'
        definition['schedule']['decay_fraction'] = 0.1
        with self.assertRaisesRegex(ExperimentConfigError, 'must be null'):
            self.load_definition(definition)

        definition = self.version_two_definition()
        definition['optimizer']['muon']['momentum']['start'] = 0.85
        definition['optimizer']['muon']['momentum']['warmup_targets'] = 0
        with self.assertRaisesRegex(ExperimentConfigError, 'positive warmup'):
            self.load_definition(definition)

        definition = self.version_two_definition()
        definition['initialization']['zero_output_projections'] = ['attention', 'attention']
        with self.assertRaisesRegex(ExperimentConfigError, 'duplicates'):
            self.load_definition(definition)

        definition = self.version_two_definition()
        definition['initialization']['zero_output_projections'] = [[]]
        with self.assertRaisesRegex(ExperimentConfigError, 'must be strings'):
            self.load_definition(definition)

        definition = self.version_two_definition()
        definition['optimizer']['muon']['momentum'] = {
            'start': 0.96,
            'end': 0.95,
            'warmup_targets': 2_457_600,
        }
        with self.assertRaisesRegex(ExperimentConfigError, 'cannot exceed'):
            self.load_definition(definition)

    def test_momentum_warmup(self):
        self.assertEqual(momentum_at_step(0, 0.85, 0.95, 300), 0.85)
        self.assertAlmostEqual(momentum_at_step(150, 0.85, 0.95, 300), 0.9)
        self.assertEqual(momentum_at_step(300, 0.85, 0.95, 300), 0.95)
        self.assertEqual(momentum_at_step(0, 0.95, 0.95, 0), 0.95)


if __name__ == '__main__':
    unittest.main()
