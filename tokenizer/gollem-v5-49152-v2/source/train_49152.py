#!/usr/bin/env python3
"""Train the pinned 49,152-token ByteLevel BPE from ordered Parquet shards."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
from pathlib import Path

import pyarrow
import pyarrow.parquet as pq
import tokenizers

DATASET_REPO = "SlayerLab/minimal-en-corpus-2.5b-v2"
DATASET_REVISION = "49916cc28d24a2fcb3f48c28bd422b74c83b2390"
TRAINER_REPO = "SlayerLab/gollem-v5-ckpts"
TRAINER_REVISION = "2a8d44e6a48e6966d1341c65a4e707b84f80f8ec"
VOCAB_SIZE = 49_152
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RECIPE = Path(__file__).with_name("train_tokenizer.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_recipe(source: Path):
    spec = importlib.util.spec_from_file_location("gollem_v5_train_tokenizer", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load tokenizer recipe: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="dataset export root")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    data = args.data.resolve()
    output_dir = args.output_dir.resolve()
    source = args.recipe.resolve()
    target = output_dir / "tokenizer.json"
    manifest_path = output_dir / "manifest.json"
    if target.exists() or manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact in {output_dir}")

    export_manifest = json.loads(
        (data / "manifests/parquet-export-manifest.json").read_text(encoding="utf-8")
    )
    expected = {
        item["path"]: item
        for item in export_manifest["files"]
        if item["split"] == "train"
    }
    shards = sorted((data / "train").glob("*.parquet"))
    actual_paths = [str(path.relative_to(data)) for path in shards]
    if actual_paths != sorted(expected):
        raise ValueError(f"training shard set mismatch: {actual_paths!r}")

    shard_records = []
    for path in shards:
        relative = str(path.relative_to(data))
        item = expected[relative]
        size = path.stat().st_size
        rows = pq.ParquetFile(path).metadata.num_rows
        digest = sha256(path)
        if size != item["bytes"] or rows != item["rows"] or digest != item["sha256"]:
            raise ValueError(f"corpus provenance mismatch: {relative}")
        shard_records.append(
            {"path": relative, "bytes": size, "rows": rows, "sha256": digest}
        )

    recipe = load_recipe(source)
    if recipe.SPECIAL != SPECIAL:
        raise ValueError(f"unexpected special-token recipe: {recipe.SPECIAL!r}")

    def documents():
        for path in shards:
            yield from recipe.iter_text(str(path), col="text")

    tokenizer, trainer = recipe.build(VOCAB_SIZE)
    tokenizer.train_from_iterator(documents(), trainer=trainer)
    if tokenizer.get_vocab_size() != VOCAB_SIZE:
        raise ValueError(
            f"trained vocabulary is {tokenizer.get_vocab_size()}, expected {VOCAB_SIZE}"
        )
    special_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL}
    if special_ids != {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}:
        raise ValueError(f"unexpected special-token ids: {special_ids!r}")
    probes = [
        "Tokenizer smoke test.",
        " leading space",
        "naïve café — Δ",
        "line one\nline two",
    ]
    for probe in probes:
        decoded = tokenizer.decode(tokenizer.encode(probe).ids)
        if decoded != probe:
            raise ValueError(f"round-trip failed: {probe!r} -> {decoded!r}")

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".json.tmp")
    tokenizer.save(str(temporary))
    os.replace(temporary, target)
    artifact_sha = sha256(target)
    manifest = {
        "schema_version": 1,
        "artifact": {
            "path": target.name,
            "sha256": artifact_sha,
            "vocab_size": VOCAB_SIZE,
            "special_tokens": special_ids,
            "model": "BPE",
            "pre_tokenizer": "ByteLevel(add_prefix_space=False)",
            "decoder": "ByteLevel",
        },
        "dataset": {
            "repo_id": DATASET_REPO,
            "revision": DATASET_REVISION,
            "train_rows": sum(item["rows"] for item in shard_records),
            "train_bytes": sum(item["bytes"] for item in shard_records),
            "shards": shard_records,
        },
        "recipe": {
            "repo_id": TRAINER_REPO,
            "revision": TRAINER_REVISION,
            "path": source.name,
            "sha256": sha256(source),
            "adaptation": (
                "Imported build() and iter_text(); streamed all sorted training "
                "Parquet shards instead of one file; selected vocab_size=49152."
            ),
        },
        "runtime": {
            "python": platform.python_version(),
            "pyarrow": pyarrow.__version__,
            "tokenizers": tokenizers.__version__,
            "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS"),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "tokenizer": str(target),
                "sha256": artifact_sha,
                "vocab_size": VOCAB_SIZE,
                "train_rows": manifest["dataset"]["train_rows"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
