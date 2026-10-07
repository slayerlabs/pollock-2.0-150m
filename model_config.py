"""Strict model-architecture JSON loading."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path
from typing import Any, Mapping

from experiment_config import (
    NAME_PATTERN,
    ExperimentConfigError,
    _canonical_json,
    _reject_constant,
    _require_exact_keys,
    _require_int,
    _require_number,
    _require_object,
    _strict_object,
)


SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parent

ARCHITECTURE_KEYS = {
    "block_size",
    "vocab_size",
    "n_layer",
    "n_head",
    "n_kv_head",
    "n_embd",
    "n_inner",
    "mlp_variant",
    "rope_theta",
    "bias",
    "dropout",
    "max_model_params",
}


def load_model_spec(path: str | Path) -> dict[str, Any]:
    """Load one model spec and return metadata plus flat train.py overrides."""
    spec_path = Path(path)
    try:
        raw_bytes = spec_path.read_bytes()
        data = json.loads(
            raw_bytes,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except OSError as exc:
        raise ExperimentConfigError(f"cannot read model spec {spec_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ExperimentConfigError(f"invalid JSON in {spec_path}: {exc}") from exc

    root = _require_object(data, "model spec")
    _require_exact_keys(root, {"schema_version", "name", "architecture"}, "model spec")
    if _require_int(root["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ExperimentConfigError(f"schema_version must be {SCHEMA_VERSION}")
    name = root["name"]
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise ExperimentConfigError(
            "name must contain only lowercase letters, digits, and internal hyphens"
        )

    arch = _require_object(root["architecture"], "architecture")
    _require_exact_keys(arch, ARCHITECTURE_KEYS, "architecture")

    n_head = _require_int(arch["n_head"], "architecture.n_head")
    n_kv_head = _require_int(arch["n_kv_head"], "architecture.n_kv_head")
    n_embd = _require_int(arch["n_embd"], "architecture.n_embd")
    if n_embd % n_head:
        raise ExperimentConfigError("architecture.n_embd must be divisible by n_head")
    if n_head % n_kv_head:
        raise ExperimentConfigError("architecture.n_head must be divisible by n_kv_head")
    if (n_embd // n_head) % 2:
        raise ExperimentConfigError("head dimension must be even for RoPE")

    mlp_variant = arch["mlp_variant"]
    if mlp_variant not in {"gelu", "swiglu"}:
        raise ExperimentConfigError("architecture.mlp_variant must be gelu or swiglu")
    if not isinstance(arch["bias"], bool):
        raise ExperimentConfigError("architecture.bias must be a boolean")
    dropout = _require_number(arch["dropout"], "architecture.dropout")
    if dropout >= 1:
        raise ExperimentConfigError("architecture.dropout must be in [0, 1)")
    rope_theta = _require_number(arch["rope_theta"], "architecture.rope_theta")
    if rope_theta <= 0:
        raise ExperimentConfigError("architecture.rope_theta must be positive")

    overrides = {
        "block_size": _require_int(arch["block_size"], "architecture.block_size"),
        "vocab_size": _require_int(arch["vocab_size"], "architecture.vocab_size"),
        "n_layer": _require_int(arch["n_layer"], "architecture.n_layer"),
        "n_head": n_head,
        "n_kv_head": n_kv_head,
        "n_embd": n_embd,
        "n_inner": _require_int(arch["n_inner"], "architecture.n_inner"),
        "mlp_variant": mlp_variant,
        "rope_theta": rope_theta,
        "bias": arch["bias"],
        "dropout": dropout,
        "max_model_params": _require_int(
            arch["max_model_params"], "architecture.max_model_params", minimum=0
        ),
    }
    return {
        "path": str(spec_path),
        "name": name,
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "canonical_json": _canonical_json(root),
        "overrides": overrides,
    }


def resolve_baseline(
    config_path: str | Path, model_spec: str | Path | None = None
) -> Mapping[str, Any]:
    """Run a Python baseline config and apply its model spec, as train.py does."""
    baseline = runpy.run_path(str(config_path))
    spec = model_spec if model_spec is not None else baseline.get("model_spec", "")
    if spec:
        spec_path = Path(spec)
        loaded = load_model_spec(spec_path if spec_path.is_absolute() else ROOT / spec_path)
        baseline.update(loaded["overrides"])
        baseline["model_spec"] = str(spec)
        baseline["model_spec_name"] = loaded["name"]
        baseline["model_spec_sha256"] = loaded["sha256"]
    return baseline
