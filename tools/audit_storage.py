#!/usr/bin/env python3
"""Audit a mounted training workspace against the checkpoint peak."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


DEFAULT_CHECKPOINT_BYTES = 1_048_183_601


def allocated_bytes(stat_result):
    blocks = getattr(stat_result, "st_blocks", None)
    return blocks * 512 if blocks is not None else stat_result.st_size


def scan_tree(root):
    root = Path(root)
    seen = set()
    top_level = defaultdict(int)
    checkpoints = []
    total = 0
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [
            name
            for name in dirnames
            if not (Path(directory) / name).is_symlink()
        ]
        for filename in filenames:
            path = Path(directory) / filename
            if path.is_symlink():
                continue
            stat_result = path.stat()
            inode = (stat_result.st_dev, stat_result.st_ino)
            if inode in seen:
                continue
            seen.add(inode)
            size = allocated_bytes(stat_result)
            total += size
            relative = path.relative_to(root)
            bucket = relative.parts[0] if len(relative.parts) > 1 else "."
            top_level[bucket] += size
            if filename.startswith("ckpt-") and filename.endswith((".pt", ".pt.tmp")):
                checkpoints.append({
                    "path": str(path),
                    "allocated_bytes": size,
                    "logical_bytes": stat_result.st_size,
                    "links": stat_result.st_nlink,
                })
    return {
        "allocated_bytes": total,
        "top_level_allocated_bytes": dict(sorted(top_level.items())),
        "unique_checkpoint_bytes": sum(item["allocated_bytes"] for item in checkpoints),
        "unique_checkpoints": checkpoints,
    }


def audit(
    root,
    *,
    capacity_bytes,
    reserve_bytes,
    checkpoint_bytes,
    checkpoint_keep,
    active_seeds,
):
    if checkpoint_keep < 0 or active_seeds < 1:
        raise ValueError("checkpoint_keep must be non-negative and active_seeds positive")
    scan = scan_tree(root)
    persistent_states_per_seed = max(checkpoint_keep, 1) + 1
    transient_states_per_seed = persistent_states_per_seed + 1
    active_peak = checkpoint_bytes * transient_states_per_seed * active_seeds
    required_free = reserve_bytes + active_peak
    budget_free = capacity_bytes - scan["allocated_bytes"]
    statvfs = os.statvfs(root)
    result = {
        "schema_version": 1,
        "root": str(Path(root).resolve()),
        "capacity_bytes": capacity_bytes,
        "allocated_bytes": scan["allocated_bytes"],
        "budget_free_bytes": budget_free,
        "statvfs_available_bytes": statvfs.f_bavail * statvfs.f_frsize,
        "reserve_bytes": reserve_bytes,
        "checkpoint_bytes": checkpoint_bytes,
        "checkpoint_keep": checkpoint_keep,
        "active_seeds": active_seeds,
        "persistent_checkpoint_states_per_seed": persistent_states_per_seed,
        "transient_checkpoint_states_per_seed": transient_states_per_seed,
        "active_checkpoint_peak_bytes": active_peak,
        "required_free_bytes": required_free,
        "ready": budget_free >= required_free,
        "top_level_allocated_bytes": scan["top_level_allocated_bytes"],
        "unique_checkpoint_bytes": scan["unique_checkpoint_bytes"],
        "unique_checkpoints": scan["unique_checkpoints"],
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("/workspace"))
    parser.add_argument("--capacity-gb", type=float, default=50.0)
    parser.add_argument("--reserve-gb", type=float, default=8.0)
    parser.add_argument("--checkpoint-bytes", type=int, default=DEFAULT_CHECKPOINT_BYTES)
    parser.add_argument("--checkpoint-keep", type=int, default=0)
    parser.add_argument("--active-seeds", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(
        args.root,
        capacity_bytes=int(args.capacity_gb * 1_000_000_000),
        reserve_bytes=int(args.reserve_gb * 1_000_000_000),
        checkpoint_bytes=args.checkpoint_bytes,
        checkpoint_keep=args.checkpoint_keep,
        active_seeds=args.active_seeds,
    )
    content = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    print(content, end="")
    raise SystemExit(0 if result["ready"] else 1)


if __name__ == "__main__":
    main()
