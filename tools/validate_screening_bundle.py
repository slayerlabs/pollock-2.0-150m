#!/usr/bin/env python3
"""Verify a portable screening corpus and, for the plan's arm, its frozen experiment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_config import load_experiment
from model_config import resolve_baseline
from corpus_check import bundle_path, sha256_file

DEFAULT_CONFIG = Path("config/train_pollock.py")
DEFAULT_EXPERIMENT = Path("experiments/pretrain-500m-screen.json")
DEFAULT_PLAN = Path("screening_corpus_plan.json")


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def rooted(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def relative(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_bundle(
    root: Path,
    *,
    config_path: Path = DEFAULT_CONFIG,
    experiment_path: Path = DEFAULT_EXPERIMENT,
    plan_path: Path = DEFAULT_PLAN,
    data_dir: Path | None = None,
) -> dict:
    root = root.resolve()
    config_path = rooted(root, config_path)
    experiment_path = rooted(root, experiment_path)
    plan_path = rooted(root, plan_path)
    config = resolve_baseline(config_path)
    experiment = load_experiment(experiment_path, config)
    resolved = experiment["overrides"]
    plan = load_json(plan_path)

    arms = plan.get("arms")
    require(isinstance(arms, list) and len(arms) == 1, "screening plan must contain one arm")
    arm = arms[0]
    screen_arm = arm["experiment"] == relative(root, experiment_path)
    tokenizer_plan = arm.get("tokenizer", {})
    training_plan = plan.get("training", {})
    dataset_plan = plan.get("dataset", {})

    data_dir_override = data_dir is not None
    data_dir = rooted(root, data_dir if data_dir_override else config["data_dir"])
    tokenizer_path = Path(bundle_path(str(data_dir), config["tokenizer_file"]))
    corpus_manifest_path = Path(bundle_path(str(data_dir), config["corpus_manifest"]))
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    assets_path = data_dir / "assets_manifest.json"
    manifest = load_json(corpus_manifest_path)
    assets = load_json(assets_path)

    require(config["train_passes"] == 1, "screening bundle must run for exactly one pass")
    require(config["vocab_size"] == plan["vocab_size"] == 49_152, "vocabulary must be 49,152")
    require(config["dataset"] == arm["dataset_name"], "config dataset does not match plan arm")
    require(
        relative(root, rooted(root, config["corpus_plan"])) == relative(root, plan_path),
        "config corpus_plan does not match selected plan",
    )
    if not data_dir_override:
        require(
            relative(root, data_dir) == tokenizer_plan["repo_path"],
            "config data_dir does not match plan repo_path",
        )
    plan_tokenizer_rel = Path(tokenizer_plan["artifact_path"]).relative_to(
        tokenizer_plan["repo_path"]
    )
    try:
        tokenizer_rel = tokenizer_path.resolve().relative_to(data_dir.resolve())
    except ValueError:
        tokenizer_rel = None
    require(
        tokenizer_rel == plan_tokenizer_rel,
        "config tokenizer_file does not match plan artifact_path",
    )
    require(
        config["dataset_revision"] == dataset_plan["revision"] == manifest["dataset_revision"],
        "dataset revision mismatch",
    )
    require(
        dataset_plan["repo_id"] == manifest["dataset_repo_id"] == assets["dataset_repo_id"],
        "dataset repository mismatch",
    )
    require(
        corpus_manifest_path.resolve() == (data_dir / "manifest.json").resolve(),
        "corpus manifest must be the bundle manifest.json",
    )

    require(
        config["expected_train_tokens"] == manifest["train_token_count"],
        "train token count mismatch",
    )
    require(
        config["expected_val_tokens"] == manifest["val_token_count"],
        "validation token count mismatch",
    )

    target_tokens = training_plan["target_tokens"]
    targets_per_update = training_plan["targets_per_update"]
    updates = training_plan["updates"]
    require(target_tokens == targets_per_update * updates, "screening plan budget is inconsistent")
    if screen_arm:
        require(resolved["target_tokens"] == target_tokens, "experiment target does not match corpus plan")
        require(
            resolved["global_targets_per_update"] == targets_per_update,
            "experiment global batch does not match corpus plan",
        )
        require(resolved["max_iters"] == updates, "experiment update count does not match corpus plan")
        require(resolved["expected_world_size"] == 1, "portable screen must use one GPU")
        require(
            manifest["train_token_count"] == target_tokens + 1,
            "train token count must be exactly target_tokens + 1",
        )

    expected = {
        train_path: (config["expected_train_sha256"], manifest["train_bin_sha256"], manifest["train_token_count"] * 2),
        val_path: (config["expected_val_sha256"], manifest["val_bin_sha256"], manifest["val_token_count"] * 2),
        tokenizer_path: (
            config["expected_tokenizer_sha256"],
            manifest["prepared_tokenizer_sha256"],
            None,
        ),
    }
    file_records = {}
    for path, (config_sha, manifest_sha, expected_bytes) in expected.items():
        require(path.is_file(), f"required screening file is missing: {path}")
        size = path.stat().st_size
        if expected_bytes is not None:
            require(size == expected_bytes, f"unexpected byte size for {path}: {size}")
        measured_sha = sha256_file(path)
        require(config_sha == manifest_sha == measured_sha, f"SHA-256 mismatch for {path}")
        file_records[relative(root, path)] = {"bytes": size, "sha256": measured_sha}

    tokenizer_sha = file_records[relative(root, tokenizer_path)]["sha256"]
    require(tokenizer_sha == tokenizer_plan["sha256"], "plan tokenizer SHA-256 mismatch")
    tokenizer_json = load_json(tokenizer_path)
    tokenizer_vocab = tokenizer_json.get("model", {}).get("vocab")
    require(
        isinstance(tokenizer_vocab, dict) and len(tokenizer_vocab) == plan["vocab_size"],
        "tokenizer JSON vocabulary size mismatch",
    )
    require(
        set(tokenizer_vocab.values()) == set(range(plan["vocab_size"])),
        "tokenizer JSON IDs must cover the complete vocabulary exactly once",
    )
    require(
        {
            token: tokenizer_vocab.get(token)
            for token in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
        }
        == {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2},
        "tokenizer special-token IDs mismatch",
    )
    require(
        assets["prepared_tokenizer_sha256"] == assets["tokenizer_source_sha256"] == tokenizer_sha,
        "asset manifest tokenizer SHA-256 mismatch",
    )
    require(assets["dataset_revision"] == config["dataset_revision"], "asset dataset revision mismatch")
    require(
        assets["tokenizer_source_path"] == manifest["tokenizer_source_path"] == tokenizer_plan["source_path"],
        "tokenizer source path mismatch",
    )
    require(
        assets["tokenizer_source_revision"]
        == manifest["tokenizer_source_revision"]
        == tokenizer_plan["source_revision"],
        "tokenizer source revision mismatch",
    )

    return {
        "schema_version": 1,
        "status": "pass",
        "screen_arm": screen_arm,
        "dataset": {
            "repo_id": dataset_plan["repo_id"],
            "revision": config["dataset_revision"],
            "train_tokens": manifest["train_token_count"],
            "validation_tokens": manifest["val_token_count"],
        },
        "tokenizer": {
            "vocab_size": config["vocab_size"],
            "sha256": tokenizer_sha,
        },
        "training": {
            "expected_world_size": resolved["expected_world_size"],
            "targets_per_update": resolved["global_targets_per_update"],
            "updates": resolved["max_iters"],
            "target_tokens": resolved["target_tokens"],
        },
        "inputs": {
            "config": {"path": relative(root, config_path), "sha256": sha256_file(config_path)},
            "experiment": {"path": relative(root, experiment_path), "sha256": experiment["sha256"]},
            "plan": {"path": relative(root, plan_path), "sha256": sha256_file(plan_path)},
            "corpus_manifest": {
                "path": relative(root, corpus_manifest_path),
                "sha256": sha256_file(corpus_manifest_path),
            },
        },
        "files": dict(sorted(file_records.items())),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="validate a bundle stored outside the configured data_dir",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = verify_bundle(
        args.root,
        config_path=args.config,
        experiment_path=args.experiment,
        plan_path=args.plan,
        data_dir=args.data_dir,
    )
    content = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = rooted(args.root.resolve(), args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, output)
    print(content, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
