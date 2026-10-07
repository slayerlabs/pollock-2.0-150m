"""CPU-only tests for the 150M DDP benchmark shape resolver.

Importing tools.benchmark_ddp must not initialize torch.distributed; these
tests run on machines without CUDA and without a process group.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.benchmark_ddp import (
    COMPILE_MODES,
    effective_compile_mode,
    resolve_update_shape,
    validate_step_counts,
)

GLOBAL_TARGETS = 491_520  # 6 * 2048 * 40, the frozen 150M update shape
MICRO_BATCH = 6
CONTEXT = 2048


class ResolveUpdateShapeTests(unittest.TestCase):
    def test_baseline_shapes_for_world_1_2_4(self):
        expected_per_rank = {1: 40, 2: 20, 4: 10}
        for world_size in (1, 2, 4):
            shape = resolve_update_shape(
                GLOBAL_TARGETS, MICRO_BATCH, CONTEXT, world_size
            )
            self.assertEqual(
                shape["accumulation_steps_per_rank"],
                expected_per_rank[world_size],
            )
        # total_accumulation_steps is world-independent.
        for world_size in (1, 2, 4):
            shape = resolve_update_shape(
                GLOBAL_TARGETS, MICRO_BATCH, CONTEXT, world_size
            )
            self.assertEqual(shape["total_accumulation_steps"], 40)
            self.assertEqual(shape["micro_step_tokens"], MICRO_BATCH * CONTEXT)

    def test_micro_batch_override_keeps_global_targets_fixed(self):
        # Same global target count, smaller micro-batch: the split changes,
        # not the total work.
        for world_size, per_rank in ((1, 80), (2, 40), (4, 20)):
            shape = resolve_update_shape(
                GLOBAL_TARGETS, 3, CONTEXT, world_size
            )
            self.assertEqual(shape["total_accumulation_steps"], 80)
            self.assertEqual(shape["accumulation_steps_per_rank"], per_rank)
            self.assertEqual(shape["micro_step_tokens"], 3 * CONTEXT)

    def test_rejects_non_divisible_micro_step(self):
        with self.assertRaises(ValueError):
            resolve_update_shape(GLOBAL_TARGETS, 7, CONTEXT, 1)

    def test_rejects_non_divisible_rank_split(self):
        # 491,520 / (6*2048) = 40 total steps; 40 is not divisible by 3.
        with self.assertRaises(ValueError):
            resolve_update_shape(GLOBAL_TARGETS, MICRO_BATCH, CONTEXT, 3)

    def test_rejects_non_positive_or_non_integer_inputs(self):
        for bad in (0, -6, 1.5, "6", True):
            with self.assertRaises(ValueError):
                resolve_update_shape(GLOBAL_TARGETS, bad, CONTEXT, 1)
            with self.assertRaises(ValueError):
                resolve_update_shape(GLOBAL_TARGETS, MICRO_BATCH, bad, 1)
            with self.assertRaises(ValueError):
                resolve_update_shape(GLOBAL_TARGETS, MICRO_BATCH, CONTEXT, bad)

    def test_rejects_non_positive_targets(self):
        with self.assertRaises(ValueError):
            resolve_update_shape(0, MICRO_BATCH, CONTEXT, 1)


class EffectiveCompileModeTests(unittest.TestCase):
    class Args:
        def __init__(self, compile_mode, no_compile):
            self.compile_mode = compile_mode
            self.no_compile = no_compile

    def test_no_compile_wins_over_compile_mode(self):
        for mode in COMPILE_MODES:
            self.assertIsNone(
                effective_compile_mode(
                    self.Args(mode, no_compile=True)
                )
            )

    def test_compile_mode_passthrough(self):
        for mode in COMPILE_MODES:
            self.assertEqual(
                effective_compile_mode(self.Args(mode, no_compile=False)),
                mode,
            )

    def test_compile_modes_cover_spec(self):
        self.assertEqual(
            COMPILE_MODES,
            (
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ),
        )


class ValidateStepCountsTests(unittest.TestCase):
    def test_zero_warmup_is_allowed(self):
        validate_step_counts(0, 1)

    def test_typical_counts_are_accepted(self):
        validate_step_counts(5, 10)

    def test_rejects_negative_warmup_steps(self):
        with self.assertRaises(ValueError) as ctx:
            validate_step_counts(-1, 10)
        self.assertIn("warmup_steps", str(ctx.exception))

    def test_rejects_measure_steps_below_one(self):
        with self.assertRaises(ValueError) as ctx:
            validate_step_counts(5, 0)
        self.assertIn("measure_steps", str(ctx.exception))

    def test_rejects_non_integer_counts(self):
        for bad in (1.5, "5", True):
            with self.assertRaises(ValueError):
                validate_step_counts(5, bad)
            with self.assertRaises(ValueError):
                validate_step_counts(bad, 10)


if __name__ == "__main__":
    unittest.main()