#!/usr/bin/env python3

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import GPT, GPTConfig
from modeling_pollock import PollockConfig, PollockForCausalLM


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


MODEL_CARD_TEMPLATE = Path(__file__).resolve().parents[1] / "docs" / "model-card.md"


def render_model_card(template, values):
    """Fill `{{name}}` placeholders; fail on any placeholder without a value."""
    def substitute(match):
        name = match.group(1)
        if name not in values:
            raise KeyError(f"model card placeholder has no value: {name}")
        return str(values[name])

    return re.sub(r"\{\{(\w+)\}\}", substitute, template)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a trusted Pollock training checkpoint to Transformers."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--repo-id",
        help="repository id shown in the model card usage snippet (default: the output path)",
    )
    return parser.parse_args()


def build_transformers_model(model_args):
    eos_token_id = 0
    if model_args.get("mlp_variant") != "swiglu":
        raise ValueError("Pollock conversion requires SwiGLU")
    hf_config = PollockConfig(
        vocab_size=model_args["vocab_size"],
        block_size=model_args["block_size"],
        n_embd=model_args["n_embd"],
        n_layer=model_args["n_layer"],
        n_head=model_args["n_head"],
        n_kv_head=model_args["n_kv_head"],
        n_inner=model_args["n_inner"],
        mlp_variant="swiglu",
        dropout=model_args["dropout"],
        bias=model_args["bias"],
        rope_theta=model_args["rope_theta"],
        init_distribution=model_args.get("init_distribution", "normal"),
        init_std=model_args.get("init_std", 0.02),
        init_residual_scale=model_args.get("init_residual_scale", "gpt2"),
        init_zero_attention_output=model_args.get("init_zero_attention_output", False),
        init_zero_mlp_output=model_args.get("init_zero_mlp_output", False),
        bos_token_id=eos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=eos_token_id,
        tie_word_embeddings=True,
        use_cache=True,
    )
    PollockConfig.register_for_auto_class()
    PollockForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    return PollockForCausalLM(hf_config).eval()


def copy_native_weights(native_state, hf_model):
    hf_state = hf_model.state_dict()

    native_keys = {
        key for key in native_state
        if not key.endswith(".attn.bias")
    }
    copied_native_keys = set()
    with torch.no_grad():
        for key, target in hf_state.items():
            if key == "lm_head.weight":
                source_key = "transformer.wte.weight"
                if not torch.equal(native_state["lm_head.weight"], native_state[source_key]):
                    raise ValueError("native token embedding and LM head are not tied")
                copied_native_keys.add("lm_head.weight")
            else:
                source_key = key

            if source_key not in native_state:
                raise KeyError(f"no native tensor for {key}")
            source = native_state[source_key]
            if target.shape != source.shape:
                raise ValueError(
                    f"shape mismatch for {key}: {tuple(target.shape)} != {tuple(source.shape)}"
                )
            target.copy_(source)
            copied_native_keys.add(source_key)

    missing = native_keys - copied_native_keys
    if missing:
        raise ValueError(f"native tensors were not copied: {sorted(missing)}")
    hf_model.load_state_dict(hf_state)
    hf_model.tie_weights()


def verify_logits(native_model, hf_model, vocab_size):
    torch.manual_seed(1337)
    sequence_length = min(64, native_model.config.block_size)
    input_ids = torch.randint(0, vocab_size, (2, sequence_length))
    with torch.inference_mode():
        native_logits, _ = native_model(input_ids, targets=input_ids)
        hf_logits = hf_model(input_ids, use_cache=False).logits
    max_logit_delta = (native_logits - hf_logits).abs().max().item()
    if max_logit_delta > 1e-4:
        raise ValueError(f"logit verification failed: max delta {max_logit_delta}")
    return input_ids, max_logit_delta


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_args = checkpoint["model_args"]
    native_config = GPTConfig(**model_args)
    native_model = GPT(native_config).eval()
    native_parameters = sum(parameter.numel() for parameter in native_model.parameters())
    if native_parameters != 148_677_184:
        raise ValueError(f"unexpected 150M parameter count: {native_parameters:,}")
    native_state = {
        key.removeprefix("_orig_mod."): value
        for key, value in checkpoint["model"].items()
    }
    native_model.load_state_dict(native_state)

    hf_model = build_transformers_model(model_args)
    packaged_parameters = sum(parameter.numel() for parameter in hf_model.parameters())
    if packaged_parameters != native_parameters:
        raise ValueError(
            f"packaged parameter count {packaged_parameters:,} != native {native_parameters:,}"
        )
    copy_native_weights(native_state, hf_model)

    input_ids, max_logit_delta = verify_logits(
        native_model,
        hf_model,
        model_args["vocab_size"],
    )

    raw_tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        model_max_length=model_args["block_size"],
    )
    if len(tokenizer) != model_args["vocab_size"]:
        raise ValueError(
            f"tokenizer size {len(tokenizer)} != model vocabulary {model_args['vocab_size']}"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    model_path = args.output / "model.safetensors"
    manifest = {
        "schema_version": 1,
        "revision_id": "pretrain-150m",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": sha256(args.tokenizer),
        "model_sha256": sha256(model_path),
        "source_iteration": checkpoint.get("iter_num"),
        "tokens_processed": checkpoint.get("tokens_processed"),
        "model_args": model_args,
        "native_parameters": native_parameters,
        "packaged_parameters": packaged_parameters,
        "transformers_version": transformers.__version__,
        "verification": {
            "seed": 1337,
            "input_shape": list(input_ids.shape),
            "max_absolute_logit_delta": max_logit_delta,
        },
    }
    (args.output / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    tokens_processed = checkpoint.get("tokens_processed")
    model_card = render_model_card(
        MODEL_CARD_TEMPLATE.read_text(encoding="utf-8"),
        {
            "source_iteration": checkpoint.get("iter_num", "unknown"),
            "tokens_processed": (
                f"{tokens_processed:,}" if tokens_processed is not None else "unknown"
            ),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "model_sha256": manifest["model_sha256"],
            "repo_id": args.repo_id or str(args.output),
        },
    )
    (args.output / "README.md").write_text(model_card, encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
