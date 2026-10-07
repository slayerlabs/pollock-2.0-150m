"""Strict experiment JSON loading and token-based setting derivation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = 3
SUPPORTED_SCHEMA_VERSIONS = {1, 2, SCHEMA_VERSION}
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")

EXPERIMENT_RESOLVED_KEYS = (
    "expected_world_size",
    "batch_size",
    "global_targets_per_update",
    "gradient_accumulation_steps",
    "max_iters",
    "target_tokens",
    "muon_learning_rate",
    "muon_min_lr",
    "muon_weight_decay",
    "muon_momentum",
    "muon_momentum_start",
    "muon_momentum_warmup_iters",
    "muon_momentum_warmup_targets",
    "learning_rate",
    "min_lr",
    "adamw_weight_decay",
    "beta1",
    "beta2",
    "grad_clip",
    "lr_schedule",
    "warmup_iters",
    "warmup_targets",
    "lr_decay_iters",
    "lr_decay_targets",
    "lr_decay_fraction",
    "eval_interval",
    "log_interval",
    "model_init_source",
    "model_init_checkpoint",
    "seed",
    "init_distribution",
    "init_std",
    "init_residual_scale",
    "init_zero_attention_output",
    "init_zero_mlp_output",
    "checkpoint_keep",
    "checkpoint_interval",
    "checkpoint_best",
)


class ExperimentConfigError(ValueError):
    """Raised when an experiment file is invalid or internally inconsistent."""


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ExperimentConfigError(f"duplicate JSON key: {key!r}")
        value[key] = item
    return value


def _reject_constant(value: str) -> None:
    raise ExperimentConfigError(f"invalid JSON number: {value}")


def _require_object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ExperimentConfigError(f"{path} must be an object")
    return value


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], path: str) -> None:
    actual = set(value)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing {missing}")
        if unknown:
            details.append(f"unknown {unknown}")
        raise ExperimentConfigError(f"{path} has invalid keys: {', '.join(details)}")


def _require_int(value: Any, path: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ExperimentConfigError(f"{path} must be an integer >= {minimum}")
    return value


def _require_number(value: Any, path: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExperimentConfigError(f"{path} must be a number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ExperimentConfigError(f"{path} must be finite") from exc
    if not math.isfinite(value) or value < minimum:
        raise ExperimentConfigError(f"{path} must be finite and >= {minimum}")
    return value


def _exact_updates(targets: int, targets_per_update: int, path: str, *, allow_zero=False) -> int:
    minimum = 0 if allow_zero else 1
    targets = _require_int(targets, path, minimum=minimum)
    if targets % targets_per_update:
        raise ExperimentConfigError(
            f"{path}={targets:,} is not divisible by "
            f"batch.targets_per_update={targets_per_update:,}"
        )
    return targets // targets_per_update


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def load_experiment(path: str | Path, baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Load one experiment and return metadata plus flat train.py overrides."""
    experiment_path = Path(path)
    try:
        raw_bytes = experiment_path.read_bytes()
        data = json.loads(
            raw_bytes,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except OSError as exc:
        raise ExperimentConfigError(f"cannot read experiment {experiment_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ExperimentConfigError(f"invalid JSON in {experiment_path}: {exc}") from exc

    root = _require_object(data, "experiment")
    expected_root = {
        "schema_version",
        "name",
        "batch",
        "optimizer",
        "schedule",
        "run",
        "initialization",
    }
    if root.get("schema_version") == 3:
        expected_root.add("checkpoint")
    _require_exact_keys(root, expected_root, "experiment")
    schema_version = _require_int(root["schema_version"], "schema_version")
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ExperimentConfigError(
            f"schema_version must be one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}, "
            f"got {schema_version!r}"
        )

    name = root["name"]
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise ExperimentConfigError(
            "name must contain only lowercase letters, digits, and internal hyphens"
        )

    batch = _require_object(root["batch"], "batch")
    _require_exact_keys(
        batch,
        {"expected_world_size", "micro_batch_size_per_rank", "targets_per_update"},
        "batch",
    )
    expected_world_size = _require_int(batch["expected_world_size"], "batch.expected_world_size")
    batch_size = _require_int(batch["micro_batch_size_per_rank"], "batch.micro_batch_size_per_rank")
    targets_per_update = _require_int(batch["targets_per_update"], "batch.targets_per_update")
    block_size = _require_int(baseline.get("block_size"), "baseline.block_size")
    targets_per_micro_batch = batch_size * block_size
    if targets_per_update % targets_per_micro_batch:
        raise ExperimentConfigError(
            "batch.targets_per_update must be divisible by "
            "micro_batch_size_per_rank * block_size"
        )
    gradient_accumulation = targets_per_update // targets_per_micro_batch
    if gradient_accumulation % expected_world_size:
        raise ExperimentConfigError(
            "derived total gradient accumulation must be divisible by expected_world_size"
        )

    optimizer = _require_object(root["optimizer"], "optimizer")
    _require_exact_keys(optimizer, {"muon", "adamw", "gradient_clip"}, "optimizer")
    muon = _require_object(optimizer["muon"], "optimizer.muon")
    _require_exact_keys(
        muon,
        {"learning_rate", "min_learning_rate", "weight_decay", "momentum"},
        "optimizer.muon",
    )
    adamw = _require_object(optimizer["adamw"], "optimizer.adamw")
    _require_exact_keys(
        adamw,
        {"learning_rate", "min_learning_rate", "weight_decay", "betas"},
        "optimizer.adamw",
    )
    muon_lr = _require_number(muon["learning_rate"], "optimizer.muon.learning_rate")
    muon_min_lr = _require_number(muon["min_learning_rate"], "optimizer.muon.min_learning_rate")
    muon_weight_decay = _require_number(muon["weight_decay"], "optimizer.muon.weight_decay")
    momentum = muon["momentum"]
    if schema_version == 1:
        muon_momentum = _require_number(momentum, "optimizer.muon.momentum")
        muon_momentum_start = muon_momentum
        momentum_warmup_targets = 0
        momentum_warmup_iters = 0
    else:
        momentum = _require_object(momentum, "optimizer.muon.momentum")
        _require_exact_keys(
            momentum,
            {"start", "end", "warmup_targets"},
            "optimizer.muon.momentum",
        )
        muon_momentum_start = _require_number(
            momentum["start"], "optimizer.muon.momentum.start"
        )
        muon_momentum = _require_number(
            momentum["end"], "optimizer.muon.momentum.end"
        )
        momentum_warmup_targets = _require_int(
            momentum["warmup_targets"],
            "optimizer.muon.momentum.warmup_targets",
            minimum=0,
        )
        momentum_warmup_iters = _exact_updates(
            momentum_warmup_targets,
            targets_per_update,
            "optimizer.muon.momentum.warmup_targets",
            allow_zero=True,
        )
        if muon_momentum_start != muon_momentum and not momentum_warmup_iters:
            raise ExperimentConfigError(
                "changing optimizer.muon.momentum requires a positive warmup_targets"
            )
    if not 0 <= muon_momentum_start < 1 or not 0 <= muon_momentum < 1:
        raise ExperimentConfigError("optimizer.muon.momentum values must be in [0, 1)")
    if muon_momentum_start > muon_momentum:
        raise ExperimentConfigError(
            "optimizer.muon.momentum.start cannot exceed momentum.end"
        )
    adamw_lr = _require_number(adamw["learning_rate"], "optimizer.adamw.learning_rate")
    adamw_min_lr = _require_number(adamw["min_learning_rate"], "optimizer.adamw.min_learning_rate")
    adamw_weight_decay = _require_number(adamw["weight_decay"], "optimizer.adamw.weight_decay")
    betas = adamw["betas"]
    if not isinstance(betas, list) or len(betas) != 2:
        raise ExperimentConfigError("optimizer.adamw.betas must contain exactly two numbers")
    beta1 = _require_number(betas[0], "optimizer.adamw.betas[0]")
    beta2 = _require_number(betas[1], "optimizer.adamw.betas[1]")
    if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
        raise ExperimentConfigError("optimizer.adamw.betas must be in [0, 1)")
    grad_clip = _require_number(optimizer["gradient_clip"], "optimizer.gradient_clip")
    if muon_min_lr > muon_lr or adamw_min_lr > adamw_lr:
        raise ExperimentConfigError("minimum learning rates cannot exceed maximum learning rates")

    schedule = _require_object(root["schedule"], "schedule")
    schedule_keys = {"type", "warmup_targets", "decay_horizon_targets"}
    if schema_version >= 2:
        schedule_keys.add("decay_fraction")
    _require_exact_keys(schedule, schedule_keys, "schedule")
    schedule_type = schedule["type"]
    allowed_schedule_types = {"constant", "cosine", "linear"}
    if schema_version >= 2:
        allowed_schedule_types.add("wsd")
    if schedule_type not in allowed_schedule_types:
        raise ExperimentConfigError(
            f"schedule.type must be one of {sorted(allowed_schedule_types)}"
        )
    if schema_version == 1:
        decay_fraction = 0.0
    else:
        raw_decay_fraction = schedule["decay_fraction"]
        if schedule_type == "wsd":
            decay_fraction = _require_number(
                raw_decay_fraction,
                "schedule.decay_fraction",
            )
            if not 0 < decay_fraction <= 1:
                raise ExperimentConfigError(
                    "schedule.decay_fraction must be in (0, 1] for wsd"
                )
        else:
            if raw_decay_fraction is not None:
                raise ExperimentConfigError(
                    "schedule.decay_fraction must be null unless schedule.type is wsd"
                )
            decay_fraction = 0.0
    warmup_targets = _require_int(schedule["warmup_targets"], "schedule.warmup_targets", minimum=0)
    decay_targets = _require_int(schedule["decay_horizon_targets"], "schedule.decay_horizon_targets")
    warmup_iters = _exact_updates(
        warmup_targets, targets_per_update, "schedule.warmup_targets", allow_zero=True
    )
    decay_iters = _exact_updates(
        decay_targets, targets_per_update, "schedule.decay_horizon_targets"
    )
    if schedule_type != "constant" and decay_iters <= warmup_iters:
        raise ExperimentConfigError("decay horizon must be after warmup")
    if schedule_type == "wsd" and decay_iters * (1.0 - decay_fraction) <= warmup_iters:
        raise ExperimentConfigError("wsd stable phase must end after warmup")

    run = _require_object(root["run"], "run")
    run_keys = {"target_tokens"}
    if schema_version == 2:
        run_keys.add("checkpoint_keep")
    _require_exact_keys(run, run_keys, "run")
    target_tokens = _require_int(run["target_tokens"], "run.target_tokens")
    max_iters = _exact_updates(target_tokens, targets_per_update, "run.target_tokens")
    checkpoint_keep = _require_int(
        run["checkpoint_keep"] if schema_version == 2 else baseline.get("checkpoint_keep"),
        "run.checkpoint_keep" if schema_version == 2 else "baseline.checkpoint_keep",
        minimum=0,
    )

    checkpoint_interval = 0
    checkpoint_best = True
    if schema_version == 3:
        checkpoint = _require_object(root["checkpoint"], "checkpoint")
        _require_exact_keys(
            checkpoint, {"interval_targets", "keep", "save_best"}, "checkpoint"
        )
        checkpoint_interval = _exact_updates(
            _require_int(
                checkpoint["interval_targets"], "checkpoint.interval_targets", minimum=0
            ),
            targets_per_update,
            "checkpoint.interval_targets",
            allow_zero=True,
        )
        checkpoint_keep = _require_int(checkpoint["keep"], "checkpoint.keep", minimum=0)
        if not isinstance(checkpoint["save_best"], bool):
            raise ExperimentConfigError("checkpoint.save_best must be a boolean")
        checkpoint_best = checkpoint["save_best"]

    initialization = _require_object(root["initialization"], "initialization")
    initialization_keys = {
        "source",
        "checkpoint",
        "seed",
        "distribution",
        "std",
        "residual_scaling",
    }
    if schema_version >= 2:
        initialization_keys.add("zero_output_projections")
    _require_exact_keys(initialization, initialization_keys, "initialization")
    init_source = initialization["source"]
    if init_source not in {"scratch", "checkpoint"}:
        raise ExperimentConfigError("initialization.source must be scratch or checkpoint")
    init_checkpoint = initialization["checkpoint"]
    if init_source == "scratch" and init_checkpoint is not None:
        raise ExperimentConfigError("scratch initialization requires checkpoint=null")
    if init_source == "checkpoint" and (
        not isinstance(init_checkpoint, str) or not init_checkpoint
    ):
        raise ExperimentConfigError("checkpoint initialization requires a checkpoint path")
    seed = _require_int(initialization["seed"], "initialization.seed", minimum=0)
    distribution = initialization["distribution"]
    if distribution not in {"normal", "truncated_normal"}:
        raise ExperimentConfigError(
            "initialization.distribution must be normal or truncated_normal"
        )
    init_std = _require_number(initialization["std"], "initialization.std")
    if init_std <= 0:
        raise ExperimentConfigError("initialization.std must be greater than zero")
    residual_scale = initialization["residual_scaling"]
    if residual_scale not in {"gpt2", "none"}:
        raise ExperimentConfigError("initialization.residual_scaling must be gpt2 or none")
    zero_output_projections = (
        initialization["zero_output_projections"] if schema_version >= 2 else []
    )
    if not isinstance(zero_output_projections, list):
        raise ExperimentConfigError("initialization.zero_output_projections must be a list")
    if any(not isinstance(name, str) for name in zero_output_projections):
        raise ExperimentConfigError(
            "initialization.zero_output_projections values must be strings"
        )
    if len(zero_output_projections) != len(set(zero_output_projections)):
        raise ExperimentConfigError(
            "initialization.zero_output_projections cannot contain duplicates"
        )
    unknown_zero_outputs = sorted(
        set(zero_output_projections) - {"attention", "mlp"}
    )
    if unknown_zero_outputs:
        raise ExperimentConfigError(
            "initialization.zero_output_projections contains unknown values: "
            f"{unknown_zero_outputs}"
        )

    baseline_targets_per_update = (
        _require_int(baseline.get("gradient_accumulation_steps"), "baseline.gradient_accumulation_steps")
        * _require_int(baseline.get("batch_size"), "baseline.batch_size")
        * block_size
    )
    eval_targets = _require_int(baseline.get("eval_interval"), "baseline.eval_interval") * baseline_targets_per_update
    log_targets = _require_int(baseline.get("log_interval"), "baseline.log_interval") * baseline_targets_per_update
    eval_interval = _exact_updates(eval_targets, targets_per_update, "derived eval target interval")
    log_interval = _exact_updates(log_targets, targets_per_update, "derived log target interval")

    overrides = {
        "expected_world_size": expected_world_size,
        "batch_size": batch_size,
        "global_targets_per_update": targets_per_update,
        "gradient_accumulation_steps": gradient_accumulation,
        "max_iters": max_iters,
        "target_tokens": target_tokens,
        "muon_learning_rate": muon_lr,
        "muon_min_lr": muon_min_lr,
        "muon_weight_decay": muon_weight_decay,
        "muon_momentum": muon_momentum,
        "muon_momentum_start": muon_momentum_start,
        "muon_momentum_warmup_iters": momentum_warmup_iters,
        "muon_momentum_warmup_targets": momentum_warmup_targets,
        "learning_rate": adamw_lr,
        "min_lr": adamw_min_lr,
        "adamw_weight_decay": adamw_weight_decay,
        "beta1": beta1,
        "beta2": beta2,
        "grad_clip": grad_clip,
        "lr_schedule": schedule_type,
        "decay_lr": schedule_type != "constant",
        "warmup_iters": warmup_iters,
        "warmup_targets": warmup_targets,
        "lr_decay_iters": decay_iters,
        "lr_decay_targets": decay_targets,
        "lr_decay_fraction": decay_fraction,
        "eval_interval": eval_interval,
        "log_interval": log_interval,
        "model_init_source": init_source,
        "model_init_checkpoint": init_checkpoint or "",
        "seed": seed,
        "init_distribution": distribution,
        "init_std": init_std,
        "init_residual_scale": residual_scale,
        "init_zero_attention_output": "attention" in zero_output_projections,
        "init_zero_mlp_output": "mlp" in zero_output_projections,
        "checkpoint_keep": checkpoint_keep,
        "checkpoint_interval": checkpoint_interval,
        "checkpoint_best": checkpoint_best,
        "out_dir": f"out-{name}",
        "tracking_run_name": name,
    }
    return {
        "path": str(experiment_path),
        "name": name,
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "canonical_json": _canonical_json(root),
        "overrides": overrides,
    }


def resolved_experiment(config: Mapping[str, Any]) -> dict[str, Any]:
    return {key: config[key] for key in EXPERIMENT_RESOLVED_KEYS}


def learning_rate_at_step(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    decay_steps: int,
    schedule: str,
    decay_fraction: float = 0.0,
) -> float:
    """Return one optimizer LR for a validated experiment schedule."""
    if step < warmup_steps:
        return max_lr * (step + 1) / (warmup_steps + 1)
    if schedule == "constant":
        return max_lr
    if step > decay_steps:
        return min_lr
    if decay_steps <= warmup_steps:
        raise ExperimentConfigError("decay_steps must be greater than warmup_steps")
    schedule_start = warmup_steps
    if schedule == "wsd":
        if not 0 < decay_fraction <= 1:
            raise ExperimentConfigError("wsd decay_fraction must be in (0, 1]")
        schedule_start = decay_steps * (1.0 - decay_fraction)
        if schedule_start <= warmup_steps:
            raise ExperimentConfigError("wsd stable phase must end after warmup")
        if step <= schedule_start:
            return max_lr
    ratio = (step - schedule_start) / (decay_steps - schedule_start)
    if not 0 <= ratio <= 1:
        raise ExperimentConfigError("schedule ratio is outside [0, 1]")
    if schedule == "cosine":
        coefficient = 0.5 * (1.0 + math.cos(math.pi * ratio))
    elif schedule == "linear":
        coefficient = 1.0 - ratio
    elif schedule == "wsd":
        coefficient = 1.0 - ratio
    else:
        raise ExperimentConfigError(f"unsupported schedule: {schedule}")
    return min_lr + coefficient * (max_lr - min_lr)


def momentum_at_step(
    step: int,
    start_momentum: float,
    end_momentum: float,
    warmup_steps: int,
) -> float:
    """Return Muon momentum, including an optional linear warmup."""
    if warmup_steps < 0:
        raise ExperimentConfigError("momentum warmup_steps must be non-negative")
    if not 0 <= start_momentum < 1 or not 0 <= end_momentum < 1:
        raise ExperimentConfigError("momentum values must be in [0, 1)")
    if not warmup_steps or step >= warmup_steps:
        return end_momentum
    if step < 0:
        raise ExperimentConfigError("momentum step must be non-negative")
    ratio = step / warmup_steps
    return start_momentum + ratio * (end_momentum - start_momentum)
