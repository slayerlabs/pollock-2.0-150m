import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
import unittest.mock
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from experiment_config import load_experiment
from model import GPT, GPTConfig
from model_config import resolve_baseline
from token_loader import SequentialTokenLoader


class PollockModelTests(unittest.TestCase):
    def test_active_screen_recipe_matches_frozen_budget(self):
        root = Path(__file__).parents[1]
        baseline = resolve_baseline(root / 'config' / 'train_pollock.py')
        recipe = load_experiment(
            root / 'experiments' / 'pretrain-500m-screen.json', baseline
        )
        resolved = recipe['overrides']
        targets_per_update = resolved['global_targets_per_update']
        self.assertEqual(targets_per_update, 491_520)
        self.assertEqual(resolved['gradient_accumulation_steps'], 40)
        self.assertEqual(resolved['max_iters'], 1_017)
        self.assertEqual(targets_per_update * resolved['max_iters'], 499_875_840)
        self.assertEqual(resolved['muon_learning_rate'], 0.01)
        self.assertEqual(resolved['learning_rate'], 3e-4)
        self.assertEqual(resolved['warmup_iters'], 100)
        self.assertEqual(resolved['eval_interval'], 250)
        self.assertEqual(resolved['log_interval'], 10)

    def test_150m_shape_uses_parameter_budget(self):
        config = GPTConfig(
            block_size=2048,
            vocab_size=49152,
            n_layer=32,
            n_head=9,
            n_kv_head=3,
            n_embd=576,
            n_inner=1664,
            mlp_variant='swiglu',
            rope_theta=10000.0,
            dropout=0.0,
            bias=False,
        )
        with redirect_stdout(StringIO()), torch.device('meta'):
            model = GPT(config)
        self.assertEqual(model.validate_num_params(150_000_000), 148_673_088)
        with self.assertRaises(ValueError):
            model.validate_num_params(148_000_000)
        with redirect_stdout(StringIO()):
            optimizers = model.configure_optimizers(
                adamw_weight_decay=0.02,
                learning_rate=3e-4,
                betas=(0.9, 0.95),
                device_type='cpu',
                muon_weight_decay=0.03,
            )
        self.assertEqual(
            sum(
                parameter.numel()
                for group in optimizers['muon'].param_groups
                for parameter in group['params']
            ),
            120_324_096,
        )
        self.assertEqual(
            sum(
                parameter.numel()
                for group in optimizers['adamw'].param_groups
                for parameter in group['params']
            ),
            28_348_992,
        )
        self.assertEqual(optimizers['muon'].param_groups[0]['weight_decay'], 0.03)
        self.assertEqual(optimizers['adamw'].param_groups[0]['weight_decay'], 0.02)
        self.assertEqual(optimizers['adamw'].param_groups[1]['weight_decay'], 0.0)

    def test_optimizer_partition_and_state_round_trip(self):
        config = GPTConfig(
            block_size=8,
            vocab_size=32,
            n_layer=2,
            n_head=2,
            n_kv_head=1,
            n_embd=16,
            n_inner=48,
            mlp_variant='swiglu',
            dropout=0.0,
            bias=False,
        )
        with redirect_stdout(StringIO()):
            model = GPT(config)
            optimizers = model.configure_optimizers(
                adamw_weight_decay=0.01,
                learning_rate=3e-4,
                betas=(0.9, 0.95),
                device_type='cpu',
                muon_weight_decay=0.01,
            )

        muon_ids = {
            id(parameter)
            for group in optimizers['muon'].param_groups
            for parameter in group['params']
        }
        adamw_ids = {
            id(parameter)
            for group in optimizers['adamw'].param_groups
            for parameter in group['params']
        }
        model_ids = {id(parameter) for parameter in model.parameters()}
        self.assertFalse(muon_ids & adamw_ids)
        self.assertEqual(muon_ids | adamw_ids, model_ids)
        self.assertEqual(len(muon_ids), 8)

        tokens = torch.randint(0, config.vocab_size, (2, config.block_size))
        before = [parameter.detach().clone() for parameter in model.parameters()]
        _, loss = model(tokens, tokens)
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        self.assertTrue(any(
            not torch.equal(old, new)
            for old, new in zip(before, model.parameters())
        ))
        self.assertTrue(all(
            torch.isfinite(parameter).all()
            for parameter in model.parameters()
        ))

        with redirect_stdout(StringIO()):
            restored_model = GPT(config)
            restored_optimizers = restored_model.configure_optimizers(
                adamw_weight_decay=0.01,
                learning_rate=3e-4,
                betas=(0.9, 0.95),
                device_type='cpu',
                muon_weight_decay=0.01,
            )
        for name in optimizers:
            restored_optimizers[name].load_state_dict(
                optimizers[name].state_dict()
            )
            self.assertEqual(
                len(restored_optimizers[name].state),
                len(optimizers[name].state),
            )

    def test_initialization_is_seeded_and_configurable(self):
        config = GPTConfig(
            block_size=4,
            vocab_size=16,
            n_layer=1,
            n_head=1,
            n_kv_head=1,
            n_embd=8,
            n_inner=24,
            mlp_variant='swiglu',
            dropout=0.0,
            bias=False,
            init_distribution='truncated_normal',
            init_std=0.01,
            init_residual_scale='none',
        )
        with redirect_stdout(StringIO()):
            torch.manual_seed(123)
            first = GPT(config)
            torch.manual_seed(123)
            second = GPT(config)
            torch.manual_seed(124)
            third = GPT(config)
        self.assertTrue(all(
            torch.equal(left, right)
            for left, right in zip(first.parameters(), second.parameters())
        ))
        self.assertTrue(any(
            not torch.equal(left, right)
            for left, right in zip(first.parameters(), third.parameters())
        ))

    def test_output_projection_zero_initialization_is_selective(self):
        base = dict(
            block_size=4,
            vocab_size=16,
            n_layer=2,
            n_head=1,
            n_kv_head=1,
            n_embd=8,
            n_inner=24,
            mlp_variant='swiglu',
            dropout=0.0,
            bias=False,
        )
        with redirect_stdout(StringIO()):
            attention_zero = GPT(GPTConfig(
                **base,
                init_zero_attention_output=True,
            ))
            mlp_zero = GPT(GPTConfig(
                **base,
                init_zero_mlp_output=True,
            ))
        for block in attention_zero.transformer.h:
            self.assertEqual(torch.count_nonzero(block.attn.c_proj.weight), 0)
            self.assertGreater(torch.count_nonzero(block.mlp.c_proj.weight), 0)
        for block in mlp_zero.transformer.h:
            self.assertGreater(torch.count_nonzero(block.attn.c_proj.weight), 0)
            self.assertEqual(torch.count_nonzero(block.mlp.c_proj.weight), 0)

    def test_swiglu_matches_gated_silu_definition(self):
        config = GPTConfig(
            block_size=4,
            vocab_size=16,
            n_layer=1,
            n_head=1,
            n_kv_head=1,
            n_embd=8,
            n_inner=12,
            mlp_variant='swiglu',
            dropout=0.0,
            bias=False,
        )
        with redirect_stdout(StringIO()):
            model = GPT(config)
        mlp = model.transformer.h[0].mlp
        inputs = torch.randn(2, 4, config.n_embd)
        projected = torch.nn.functional.linear(inputs, mlp.c_fc.weight)
        gate, value = projected.chunk(2, dim=-1)
        expected = torch.nn.functional.linear(
            torch.nn.functional.silu(gate) * value,
            mlp.c_proj.weight,
        )
        self.assertTrue(torch.allclose(mlp(inputs), expected))

    def test_rope_and_gqa_shapes(self):
        config = GPTConfig(
            block_size=8,
            vocab_size=32,
            n_layer=2,
            n_head=4,
            n_kv_head=2,
            n_embd=32,
            n_inner=64,
            mlp_variant='swiglu',
            rope_theta=10000.0,
            dropout=0.0,
            bias=False,
        )
        with redirect_stdout(StringIO()):
            model = GPT(config).eval()
        attention = model.transformer.h[0].attn
        self.assertFalse(hasattr(model.transformer, 'wpe'))
        self.assertEqual(attention.head_dim, 8)
        self.assertEqual(attention.kv_dim, 16)
        self.assertEqual(attention.n_rep, 2)
        self.assertEqual(tuple(attention.c_attn.weight.shape), (64, 32))
        self.assertFalse(any('wpe' in key for key in model.state_dict()))

        tokens = torch.randint(0, config.vocab_size, (2, config.block_size))
        with torch.inference_mode():
            logits, _ = model(tokens, targets=tokens)
        self.assertEqual(tuple(logits.shape), (2, config.block_size, config.vocab_size))
        self.assertTrue(torch.isfinite(logits).all())

    def test_fused_cross_entropy_requires_liger_kernel(self):
        config = GPTConfig(
            block_size=4,
            vocab_size=16,
            n_layer=1,
            n_head=2,
            n_kv_head=1,
            n_embd=8,
            n_inner=16,
            mlp_variant='swiglu',
            rope_theta=10000.0,
            dropout=0.0,
            bias=False,
            use_fused_cross_entropy=True,
        )
        with self.assertRaises(ImportError) as ctx:
            with redirect_stdout(StringIO()):
                GPT(config)
        self.assertIn('liger-kernel', str(ctx.exception))

    def test_fused_cross_entropy_matches_dense_path(self):
        import types

        class _FakeLigerFusedLinearCrossEntropyLoss(torch.nn.Module):
            def __init__(self, ignore_index=-1, reduction='mean'):
                super().__init__()
                self.ignore_index = ignore_index
                self.reduction = reduction

            def forward(self, lin_weight, _input, target, bias=None):
                logits = torch.nn.functional.linear(_input, lin_weight, bias)
                return torch.nn.functional.cross_entropy(
                    logits, target, ignore_index=self.ignore_index,
                    reduction=self.reduction,
                )

        fake_module = types.ModuleType('liger_kernel.transformers.fused_linear_cross_entropy')
        fake_module.LigerFusedLinearCrossEntropyLoss = _FakeLigerFusedLinearCrossEntropyLoss
        fake_pkg = types.ModuleType('liger_kernel')
        fake_transformers_pkg = types.ModuleType('liger_kernel.transformers')
        modules = {
            'liger_kernel': fake_pkg,
            'liger_kernel.transformers': fake_transformers_pkg,
            'liger_kernel.transformers.fused_linear_cross_entropy': fake_module,
        }
        base_kwargs = dict(
            block_size=6,
            vocab_size=20,
            n_layer=2,
            n_head=2,
            n_kv_head=1,
            n_embd=8,
            n_inner=16,
            mlp_variant='swiglu',
            rope_theta=10000.0,
            dropout=0.0,
            bias=False,
        )
        with unittest.mock.patch.dict(sys.modules, modules):
            with redirect_stdout(StringIO()):
                fused_model = GPT(GPTConfig(**base_kwargs, use_fused_cross_entropy=True))
        with redirect_stdout(StringIO()):
            dense_model = GPT(GPTConfig(**base_kwargs, use_fused_cross_entropy=False))
        dense_model.load_state_dict(fused_model.state_dict())

        tokens = torch.randint(0, base_kwargs['vocab_size'], (2, base_kwargs['block_size']))
        for reduction in ('mean', 'sum'):
            fused_logits, fused_loss = fused_model(tokens, targets=tokens, loss_reduction=reduction)
            dense_logits, dense_loss = dense_model(tokens, targets=tokens, loss_reduction=reduction)
            self.assertIsNone(fused_logits)
            self.assertIsNotNone(dense_logits)
            self.assertTrue(torch.allclose(fused_loss, dense_loss, atol=1e-5))


class SequentialTokenLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / 'train.bin'
        np.arange(21, dtype='<u2').tofile(self.path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_two_passes_cover_each_transition_exactly(self):
        loaders = [
            SequentialTokenLoader(
                self.path,
                batch_size=2,
                block_size=4,
                passes=2,
                rank=rank,
                world_size=2,
            )
            for rank in range(2)
        ]
        self.assertEqual(loaders[0].planned_tokens(3), 40)

        targets = []
        while not loaders[0].done:
            for loader in loaders:
                _, y, _ = loader.next_batch()
                targets.extend(y[y != -1].tolist())

        self.assertEqual(targets, list(range(1, 21)) * 2)
        self.assertEqual(loaders[0].tokens_consumed, 40)
        self.assertEqual(loaders[1].tokens_consumed, 40)

    def test_loader_state_resumes_at_next_unread_sample(self):
        loader = SequentialTokenLoader(
            self.path,
            batch_size=1,
            block_size=4,
            passes=2,
            shuffle=True,
            shuffle_seed=17,
        )
        loader.next_batch()
        state = loader.state_dict()
        expected = loader.next_batch()

        resumed = SequentialTokenLoader(
            self.path,
            batch_size=1,
            block_size=4,
            passes=2,
            shuffle=True,
            shuffle_seed=17,
        )
        resumed.load_state_dict(state)
        actual = resumed.next_batch()
        self.assertTrue(torch.equal(expected[0], actual[0]))
        self.assertTrue(torch.equal(expected[1], actual[1]))
        self.assertEqual(expected[2], actual[2])

        incompatible = SequentialTokenLoader(
            self.path,
            batch_size=1,
            block_size=4,
            passes=2,
            world_size=2,
            shuffle=True,
            shuffle_seed=17,
        )
        with self.assertRaisesRegex(ValueError, 'world_size'):
            incompatible.load_state_dict(state)

        incompatible_seed = SequentialTokenLoader(
            self.path,
            batch_size=1,
            block_size=4,
            passes=2,
            shuffle=True,
            shuffle_seed=18,
        )
        with self.assertRaisesRegex(ValueError, 'shuffle_seed'):
            incompatible_seed.load_state_dict(state)

    def test_shuffled_passes_are_deterministic_permutations(self):
        def collect(seed):
            loader = SequentialTokenLoader(
                self.path,
                batch_size=1,
                block_size=4,
                passes=2,
                shuffle=True,
                shuffle_seed=seed,
            )
            samples = []
            consumed = 0
            while not loader.done:
                _, y, batch_tokens = loader.next_batch()
                samples.append(tuple(y[y != -1].tolist()))
                consumed += batch_tokens
                self.assertEqual(loader.tokens_consumed, consumed)
            return samples

        expected = {
            tuple(range(start + 1, min(start + 5, 21)))
            for start in range(0, 20, 4)
        }
        first = collect(29)
        repeated = collect(29)
        samples_per_pass = 5

        self.assertEqual(first, repeated)
        self.assertEqual(set(first[:samples_per_pass]), expected)
        self.assertEqual(set(first[samples_per_pass:]), expected)
        self.assertNotEqual(
            first[:samples_per_pass],
            first[samples_per_pass:],
        )

    def test_completed_plan_can_extend_with_new_shuffled_passes(self):
        initial = SequentialTokenLoader(
            self.path,
            batch_size=1,
            block_size=4,
            passes=2,
            shuffle=True,
            shuffle_seed=29,
        )
        while not initial.done:
            initial.next_batch()
        state = initial.state_dict()

        extended = SequentialTokenLoader(
            self.path,
            batch_size=1,
            block_size=4,
            passes=4,
            shuffle=True,
            shuffle_seed=29,
        )
        extended.load_state_dict(state)
        self.assertFalse(extended.done)
        self.assertEqual(extended.tokens_consumed, 40)

        expected = SequentialTokenLoader(
            self.path,
            batch_size=1,
            block_size=4,
            passes=4,
            shuffle=True,
            shuffle_seed=29,
        )
        for _ in range(expected.samples_per_pass * 2):
            expected.next_batch()
        expected_batch = expected.next_batch()
        actual_batch = extended.next_batch()
        self.assertTrue(torch.equal(expected_batch[0], actual_batch[0]))
        self.assertTrue(torch.equal(expected_batch[1], actual_batch[1]))
        self.assertEqual(expected_batch[2], actual_batch[2])

        while not extended.done:
            extended.next_batch()
        self.assertEqual(extended.tokens_consumed, 80)

    def test_incomplete_plan_cannot_extend_passes(self):
        initial = SequentialTokenLoader(
            self.path,
            batch_size=1,
            block_size=4,
            passes=2,
            shuffle=True,
            shuffle_seed=29,
        )
        initial.next_batch()
        extended = SequentialTokenLoader(
            self.path,
            batch_size=1,
            block_size=4,
            passes=4,
            shuffle=True,
            shuffle_seed=29,
        )
        with self.assertRaisesRegex(ValueError, 'passes'):
            extended.load_state_dict(initial.state_dict())

    def test_shuffled_ddp_ranks_cover_each_transition_once(self):
        loaders = [
            SequentialTokenLoader(
                self.path,
                batch_size=2,
                block_size=4,
                passes=1,
                rank=rank,
                world_size=2,
                shuffle=True,
                shuffle_seed=41,
            )
            for rank in range(2)
        ]

        targets = []
        while not loaders[0].done:
            for loader in loaders:
                _, y, _ = loader.next_batch()
                targets.extend(y[y != -1].tolist())

        self.assertEqual(sorted(targets), list(range(1, 21)))


class CorpusVerificationTests(unittest.TestCase):
    def test_sha256_file_matches_known_digest(self):
        tools_path = Path(__file__).parents[1] / 'tools' / 'validate_screening_bundle.py'
        spec = importlib.util.spec_from_file_location('validate_screening_bundle', tools_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'artifact.bin'
            path.write_bytes(b'pollock')
            expected = hashlib.sha256(b'pollock').hexdigest()
            self.assertEqual(module.sha256_file(path), expected)
            self.assertNotEqual(module.sha256_file(path), '0' * 64)


class TrainingIntegrationTests(unittest.TestCase):
    def test_tiny_capped_run_and_terminal_resume(self):
        project_root = Path(__file__).parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / 'data'
            data_dir.mkdir()
            tokens = (np.arange(257) % 64).astype('<u2')
            tokens.tofile(data_dir / 'train.bin')
            tokens[:129].tofile(data_dir / 'val.bin')
            out_dir = root / 'out'
            config_path = root / 'smoke_config.py'
            config_path.write_text(textwrap.dedent(f"""
                out_dir = {str(out_dir)!r}
                eval_interval = 1000
                eval_iters = 2
                eval_full_val = True
                eval_train_shuffle = True
                eval_shuffle_seed = 23
                log_interval = 20
                always_save_checkpoint = True
                checkpoint_keep = 1
                init_from = 'scratch'
                tracking_backend = 'none'
                data_dir = {str(data_dir)!r}
                data_sampling = 'sequential'
                train_passes = 2
                data_shuffle = True
                data_shuffle_seed = 17
                gradient_accumulation_steps = 2
                batch_size = 2
                block_size = 8
                n_layer = 2
                n_head = 2
                n_kv_head = 1
                n_embd = 16
                n_inner = 48
                mlp_variant = 'swiglu'
                rope_theta = 10000.0
                vocab_size = 64
                max_model_params = 100000
                dropout = 0.0
                bias = False
                max_iters = 3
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

            experiment_path = root / 'experiment.json'
            experiment_definition = {
                'schema_version': 2,
                'name': 'tiny',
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
                        'momentum': {
                            'start': 0.85,
                            'end': 0.95,
                            'warmup_targets': 64,
                        },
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
                'run': {'target_tokens': 96, 'checkpoint_keep': 0},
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
            experiment_path.write_text(json.dumps(experiment_definition))

            command = [
                sys.executable,
                'train.py',
                str(config_path),
                f'--experiment={experiment_path}',
                f'--out_dir={out_dir}',
            ]
            result = subprocess.run(
                command,
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(
                'train eval 32 tokens, val 128 tokens',
                result.stdout,
            )
            self.assertRegex(
                result.stdout,
                r'param_norm [1-9][0-9]*\.[0-9]+, update_norm 0\.000000, '
                r'update_ratio 0\.000e\+00',
            )

            checkpoint_path = out_dir / 'ckpt-latest.pt'
            checkpoint = torch.load(
                checkpoint_path,
                map_location='cpu',
                weights_only=False,
            )
            self.assertEqual(checkpoint['iter_num'], 3)
            self.assertEqual(checkpoint['tokens_processed'], 96)
            self.assertEqual(checkpoint['experiment']['name'], 'tiny')
            self.assertTrue((out_dir / 'experiment-resolved.json').is_file())
            self.assertIn('tracking_state', checkpoint)
            self.assertIsNone(checkpoint['tracking_state'])
            self.assertEqual(
                checkpoint['train_loader']['global_sample_cursor'],
                12,
            )
            self.assertEqual(set(checkpoint['optimizers']), {'muon', 'adamw'})
            self.assertEqual(
                checkpoint['optimizers']['muon']['param_groups'][0]['momentum'],
                0.95,
            )
            self.assertEqual(
                checkpoint['experiment']['resolved']['muon_momentum_start'],
                0.85,
            )
            self.assertEqual(
                checkpoint['experiment']['resolved']['muon_momentum_warmup_iters'],
                2,
            )
            best_checkpoint = torch.load(
                out_dir / 'ckpt-best.pt',
                map_location='cpu',
                weights_only=False,
            )
            self.assertEqual(best_checkpoint['iter_num'], 0)
            self.assertEqual(
                sorted(path.name for path in out_dir.glob('ckpt-step-*.pt')),
                [],
            )
            self.assertFalse((out_dir / 'ckpt.pt').exists())

            resumed = subprocess.run(
                command + ['--init_from=resume'],
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                resumed.returncode,
                0,
                resumed.stdout + resumed.stderr,
            )

            initialized_out = root / 'initialized-out'
            initialized_experiment = json.loads(json.dumps(experiment_definition))
            initialized_experiment['name'] = 'tiny-checkpoint-init'
            initialized_experiment['run']['target_tokens'] = 32
            initialized_experiment['initialization']['source'] = 'checkpoint'
            initialized_experiment['initialization']['checkpoint'] = str(checkpoint_path)
            initialized_experiment_path = root / 'checkpoint-init.json'
            initialized_experiment_path.write_text(json.dumps(initialized_experiment))
            initialized = subprocess.run(
                [
                    sys.executable,
                    'train.py',
                    str(config_path),
                    f'--experiment={initialized_experiment_path}',
                    f'--out_dir={initialized_out}',
                ],
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                initialized.returncode,
                0,
                initialized.stdout + initialized.stderr,
            )
            initialized_checkpoint = torch.load(
                initialized_out / 'ckpt-latest.pt',
                map_location='cpu',
                weights_only=False,
            )
            self.assertEqual(
                initialized_checkpoint['experiment']['resolved']['model_init_source'],
                'checkpoint',
            )
            for name, tensor in checkpoint['model'].items():
                self.assertTrue(
                    torch.equal(tensor, initialized_checkpoint['model'][name]),
                    name,
                )

            experiment_definition['optimizer']['muon']['learning_rate'] = 0.1
            experiment_path.write_text(json.dumps(experiment_definition))
            mismatched = subprocess.run(
                command + ['--init_from=resume'],
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertNotEqual(mismatched.returncode, 0)
            self.assertIn(
                'resume experiment JSON hash does not match',
                mismatched.stdout + mismatched.stderr,
            )


if __name__ == '__main__':
    unittest.main()
