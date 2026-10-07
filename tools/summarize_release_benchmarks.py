#!/usr/bin/env python3
import json
import sys
from pathlib import Path


STANDARD_TASKS = (
    "blimp",
    "lambada_openai",
    "hellaswag",
    "piqa",
    "sciq",
    "arc_easy",
    "arc_challenge",
)
OPEN_SLM_TASKS = ("hellaswag", "arc_easy", "arc_challenge", "piqa")
EXPECTED_SAMPLES = {
    "hellaswag": 10042,
    "arc_easy": 2376,
    "arc_challenge": 1172,
    "piqa": 1838,
    "arithmark-3": 1000,
}


def only_file(root, pattern):
    matches = sorted(root.rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {pattern} under {root}, found {len(matches)}")
    return matches[0]


def load_only(root, pattern):
    path = only_file(root, pattern)
    return json.loads(path.read_text()), path


def intelligence_index(scores):
    hellaswag = 100 * (scores["hellaswag"] - 25) / 75
    combined_arc = (scores["arc_easy"] + scores["arc_challenge"]) / 2
    arc = 100 * (combined_arc - 25) / 75
    piqa = 100 * (scores["piqa"] - 50) / 50
    arithmark = 100 * (scores["arithmark-3"] - 25) / 75
    return (hellaswag + arc + piqa + 0.65 * arithmark) / 3.65


def main():
    root = Path(sys.argv[1]).resolve()
    artifacts = root / "artifacts"
    manifest = json.loads(
        (root / "inputs/model/conversion_manifest.json").read_text()
    )
    if manifest.get("revision_id") != "pretrain-150m":
        raise RuntimeError("conversion manifest is not for the active 150M model")

    standard, standard_path = load_only(artifacts / "standard", "results_*.json")
    standard_results = {
        task: {
            key: value
            for key, value in standard["results"][task].items()
            if key in {"sample_len", "acc,none", "acc_norm,none", "perplexity,none"}
        }
        for task in STANDARD_TASKS
    }

    wikitext, wikitext_path = load_only(
        artifacts / "tiny-ml-wikitext", "results_*.json"
    )
    tiny_ml = {
        "blimp_accuracy": standard_results["blimp"]["acc,none"],
        "arc_easy_accuracy": standard_results["arc_easy"]["acc,none"],
        "wikitext": wikitext["results"]["wikitext"],
    }

    open_slm = {}
    for precision in ("fp32", "bfloat16"):
        lm_eval, lm_path = load_only(
            artifacts / "open-slm/lm-eval" / precision, "results_*.json"
        )
        arithmark, arith_path = load_only(
            artifacts / "open-slm/arithmark-3" / precision,
            "*_arithmark-3_results.json",
        )
        scores = {
            task: 100 * lm_eval["results"][task]["acc_norm,none"]
            for task in OPEN_SLM_TASKS
        }
        scores["arithmark-3"] = arithmark["results"]["arithmark-3"]["acc_norm"]
        counts = {
            task: int(lm_eval["results"][task]["sample_len"])
            for task in OPEN_SLM_TASKS
        }
        counts["arithmark-3"] = int(arithmark["results"]["arithmark-3"]["total"])
        if counts != EXPECTED_SAMPLES:
            raise RuntimeError(f"Unexpected {precision} sample counts: {counts}")
        open_slm[precision] = {
            "scores_percent": scores,
            "sample_counts": counts,
            "intelligence_index": intelligence_index(scores),
            "sources": {
                "lm_eval": str(lm_path.relative_to(root)),
                "arithmark_3": str(arith_path.relative_to(root)),
            },
        }

    summary = {
        "schema_version": 1,
        "revision_id": "pretrain-150m",
        "checkpoint": {
            "sha256": manifest["checkpoint_sha256"],
            "source_iteration": manifest["source_iteration"],
            "tokens_processed": manifest["tokens_processed"],
        },
        "benchmark_model": {
            "sha256": manifest["model_sha256"],
            "conversion_max_absolute_logit_delta": manifest["verification"][
                "max_absolute_logit_delta"
            ],
            "native_parameters": manifest["native_parameters"],
            "packaged_parameters": manifest["packaged_parameters"],
        },
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "standard": {
            "results": standard_results,
            "source": str(standard_path.relative_to(root)),
        },
        "tiny_ml_leaderboard": {
            **tiny_ml,
            "source": str(wikitext_path.relative_to(root)),
        },
        "open_slm_leaderboard": {
            "canonical_precision": "fp32",
            "runs": open_slm,
            "bfloat16_minus_fp32_percentage_points": {
                task: open_slm["bfloat16"]["scores_percent"][task]
                - open_slm["fp32"]["scores_percent"][task]
                for task in EXPECTED_SAMPLES
            },
        },
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
