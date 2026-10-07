#!/usr/bin/env python3
"""Rebuild the screening corpus binaries from the pinned Parquet text.

Streams the pinned dataset revision in shard order, tokenizes each document with
the frozen tokenizer, appends one <|endoftext|> after every document, and writes
little-endian uint16 `train.bin` / `val.bin`. The training split is cut at exactly
the token count recorded in the bundle manifest. Outputs are checked against the
manifest's SHA-256 values before they replace anything.

The bundle directory must already contain the frozen `manifest.json` (tracked in
this repository); this tool reproduces the binaries it describes, nothing else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus_check import sha256_file  # noqa: E402

DEFAULT_BUNDLE = ROOT / "data" / "screening_500m_gollem_v5"
TOKENIZER_MANIFEST = ROOT / "tokenizer" / "gollem-v5-49152-v2" / "manifest.json"
EOS_TOKEN = "<|endoftext|>"
BATCH_DOCUMENTS = 2048


def iter_documents(parquet_paths: Iterable[Path]) -> Iterator[str]:
    """Yield non-empty document texts in shard order, then row order."""
    for path in parquet_paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=10_000, columns=["text"]):
            for text in batch.column(0).to_pylist():
                if text:
                    yield text


def encode_stream(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    eos_id: int,
    limit: int | None = None,
) -> Iterator[np.ndarray]:
    """Yield uint16 token chunks; stop after exactly `limit` tokens when given."""
    remaining = limit
    batch: list[str] = []

    def encode(documents: list[str]) -> np.ndarray:
        tokens: list[int] = []
        for encoding in tokenizer.encode_batch(documents, add_special_tokens=False):
            tokens.extend(encoding.ids)
            tokens.append(eos_id)
        return np.asarray(tokens, dtype="<u2")

    for text in texts:
        batch.append(text)
        if len(batch) < BATCH_DOCUMENTS:
            continue
        chunk = encode(batch)
        batch = []
        if remaining is not None:
            chunk = chunk[:remaining]
            remaining -= len(chunk)
        yield chunk
        if remaining == 0:
            return
    if batch:
        chunk = encode(batch)
        if remaining is not None:
            chunk = chunk[:remaining]
        yield chunk


def write_tokens(path: Path, chunks: Iterable[np.ndarray]) -> tuple[int, str]:
    """Write chunks to `path`, returning the token count and SHA-256."""
    digest = hashlib.sha256()
    count = 0
    with path.open("wb") as handle:
        for chunk in chunks:
            data = chunk.astype("<u2", copy=False).tobytes()
            handle.write(data)
            digest.update(data)
            count += len(chunk)
    return count, digest.hexdigest()


class ShardSource:
    """Resolve Parquet shards from a local export or the pinned Hugging Face revision."""

    def __init__(self, repo_id: str, revision: str, source_dir: Path | None, cache_dir: Path | None):
        self.repo_id = repo_id
        self.revision = revision
        self.source_dir = source_dir
        self.cache_dir = cache_dir
        manifest = json.loads(TOKENIZER_MANIFEST.read_text(encoding="utf-8"))
        self.expected_sha = {
            shard["path"]: shard["sha256"] for shard in manifest["dataset"]["shards"]
        }

    def names(self, split: str) -> list[str]:
        if self.source_dir is not None:
            return sorted(
                str(path.relative_to(self.source_dir))
                for path in (self.source_dir / split).glob("*.parquet")
            )
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(self.repo_id, repo_type="dataset", revision=self.revision)
        return sorted(name for name in files if name.startswith(f"{split}/") and name.endswith(".parquet"))

    def fetch(self, name: str) -> Path:
        if self.source_dir is not None:
            path = self.source_dir / name
        else:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    self.repo_id,
                    name,
                    repo_type="dataset",
                    revision=self.revision,
                    cache_dir=self.cache_dir,
                )
            )
        expected = self.expected_sha.get(name)
        if expected is not None and sha256_file(path) != expected:
            raise ValueError(f"SHA-256 mismatch for pinned shard {name}")
        return path

    def paths(self, split: str) -> Iterator[Path]:
        for name in self.names(split):
            print(f"reading {name}", flush=True)
            yield self.fetch(name)


def build(bundle: Path, source: ShardSource, force: bool) -> None:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    tokenizer_path = ROOT / manifest["tokenizer_source_path"]
    if sha256_file(tokenizer_path) != manifest["prepared_tokenizer_sha256"]:
        raise ValueError("tokenizer does not match the bundle manifest")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise ValueError(f"tokenizer has no {EOS_TOKEN}")

    targets = {
        "train": (manifest["train_token_count"], manifest["train_bin_sha256"], "train.bin"),
        "validation": (None, manifest["val_bin_sha256"], "val.bin"),
    }
    val_tokens = manifest["val_token_count"]
    staged: dict[str, Path] = {}
    try:
        for split, (limit, expected_sha, filename) in targets.items():
            final = bundle / filename
            if final.exists() and not force:
                if sha256_file(final) == expected_sha:
                    print(f"{filename} already matches the manifest")
                    continue
                raise FileExistsError(f"{final} exists and differs; pass --force to replace it")
            temporary = final.with_name(filename + ".tmp")
            staged[filename] = temporary
            chunks = encode_stream(iter_documents(source.paths(split)), tokenizer, eos_id, limit)
            count, digest = write_tokens(temporary, chunks)
            expected_count = limit if limit is not None else val_tokens
            if count != expected_count:
                raise ValueError(f"{filename}: built {count:,} tokens, manifest says {expected_count:,}")
            if digest != expected_sha:
                raise ValueError(f"{filename}: SHA-256 {digest} != manifest {expected_sha}")
            print(f"{filename}: {count:,} tokens, sha256 {digest}")
        for filename, temporary in staged.items():
            os.replace(temporary, bundle / filename)
    finally:
        for temporary in staged.values():
            if temporary.exists():
                temporary.unlink()

    destination = bundle / "tokenizer" / "tokenizer.json"
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tokenizer_path, destination)
    meta_path = bundle / "meta.pkl"
    if not meta_path.exists():
        with meta_path.open("wb") as handle:
            pickle.dump({"vocab_size": tokenizer.get_vocab_size(), "tokenizer": "gollem-v5"}, handle)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="bundle directory holding manifest.json")
    parser.add_argument("--source-dir", type=Path, help="local export with train/ and validation/ Parquet instead of downloading")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache directory")
    parser.add_argument("--force", action="store_true", help="replace existing binaries that differ")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    source = ShardSource(
        manifest["dataset_repo_id"],
        manifest["dataset_revision"],
        args.source_dir.resolve() if args.source_dir else None,
        args.cache_dir,
    )
    build(args.bundle.resolve(), source, args.force)
    print("bundle built; verify with: python tools/validate_screening_bundle.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
