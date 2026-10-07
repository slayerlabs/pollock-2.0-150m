#!/usr/bin/env python3
"""Resolve one experiment JSON against the frozen training baseline."""

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_config import load_experiment
from model_config import resolve_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument(
        "--field",
        choices=("name", "out_dir", "sha256", "expected_world_size", "checkpoint_keep"),
    )
    args = parser.parse_args()

    baseline = resolve_baseline(ROOT / "config/train_pollock.py")
    experiment = load_experiment(args.experiment, baseline)
    result = {
        "name": experiment["name"],
        "sha256": experiment["sha256"],
        **experiment["overrides"],
    }
    if args.field:
        print(result[args.field])
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
