"""Corpus integrity checks shared by training and tooling."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

HASH_CHUNK_BYTES = 8 * 1024 * 1024
TOKEN_CHUNK = 4 * 1024 * 1024


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_path(data_dir: str, value: str) -> str:
    """Resolve a corpus-bundle file: absolute paths stay, others are bundle-relative."""
    return value if os.path.isabs(value) else os.path.join(data_dir, value)


def max_token_id(path) -> int:
    data = np.memmap(path, dtype="<u2", mode="r")
    largest = 0
    for start in range(0, len(data), TOKEN_CHUNK):
        largest = max(largest, int(data[start:start + TOKEN_CHUNK].max()))
    return largest


def check_token_ids(paths, vocab_size: int) -> None:
    """Fail when any stored token ID cannot index the model embedding."""
    for path in paths:
        largest = max_token_id(path)
        if largest >= vocab_size:
            raise ValueError(
                f"{path} contains token ID {largest}, outside vocab_size {vocab_size}"
            )


def verify_corpus(
    *,
    train_path,
    val_path,
    tokenizer_path="",
    manifest_path="",
    expected_train_sha256="",
    expected_val_sha256="",
    expected_tokenizer_sha256="",
    dataset_revision="",
) -> None:
    """Check every corpus artifact against the pinned hashes and bundle manifest."""
    manifest = {}
    if manifest_path:
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"corpus manifest is missing: {manifest_path}")
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)

    checks = (
        (train_path, expected_train_sha256, "train_bin_sha256"),
        (val_path, expected_val_sha256, "val_bin_sha256"),
        (tokenizer_path, expected_tokenizer_sha256, "prepared_tokenizer_sha256"),
    )
    for path, expected, manifest_key in checks:
        if not expected:
            continue
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"corpus artifact is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected}")
        if manifest and manifest.get(manifest_key) not in (None, expected):
            raise ValueError(f"manifest {manifest_key} does not match the pinned hash")

    if (
        dataset_revision
        and manifest.get("dataset_revision") not in (None, dataset_revision)
    ):
        raise ValueError("manifest dataset_revision does not match the configured revision")
