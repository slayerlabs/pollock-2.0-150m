---
language:
  - en
library_name: transformers
pipeline_tag: text-generation
datasets:
  - SlayerLab/minimal-en-corpus-2.5b-v2
tags:
  - pollock
  - causal-lm
  - base-model
  - fabryka-ai
---

# Pollock 2.0 150M

Pollock 2.0 is a 148,677,184-parameter decoder-only language model trained from scratch as part of the research experiments of [Fabryka AI](https://fabryka.ai/) (formerly Slayer Lab, [huggingface.co/SlayerLab](https://huggingface.co/SlayerLab)).

This is a **base model**: it was pretrained for next-token prediction only, with no instruction tuning and no safety tuning.

## This checkpoint

| | |
|---|---|
| Training step | {{source_iteration}} |
| Training targets seen | {{tokens_processed}} |
| Source checkpoint SHA-256 | `{{checkpoint_sha256}}` |
| Weights SHA-256 | `{{model_sha256}}` |

## Architecture

| Setting | Value |
|---|---:|
| Parameters (tied embeddings counted once) | 148,677,184 |
| Transformer layers | 32 |
| Width | 576 |
| Query / KV heads (grouped-query attention) | 9 / 3 |
| Head dimension | 64 |
| MLP | SwiGLU, width 1,664 |
| Position encoding | RoPE, theta 10,000 |
| Normalization | pre-norm RMSNorm; per-head QK-norm before RoPE |
| Context length | 2,048 tokens |
| Vocabulary | 49,152 (byte-level BPE, "Gollem-v5") |
| Linear biases | none |

Special tokens: `<|endoftext|>` (0, also BOS/EOS/PAD), `<|im_start|>` (1), `<|im_end|>` (2).

## Training data

English text from [`SlayerLab/minimal-en-corpus-2.5b-v2`](https://huggingface.co/datasets/SlayerLab/minimal-en-corpus-2.5b-v2) at a pinned revision: a deduplicated, quality-filtered, benchmark-decontaminated mixture of web, encyclopedic, mathematical, code-educational, book, and scientific text. Each document is separated by `<|endoftext|>`. Every document keeps the license of its upstream source; see the dataset card for the per-source terms.

## Training procedure

- Optimizer: Muon for the hidden projection matrices, AdamW for embeddings, normalization gains, and the tied output head
- Schedule: warmup-stable-decay
- Precision: bfloat16 on one NVIDIA H100
- Initialization: from scratch, seed 1337
- Full recipe and tooling: the Pollock training repository by Fabryka AI

## Evaluation

No evaluation results are reported for this checkpoint.

## Intended use and limitations

Intended for research on small language models, pretraining recipes, and as a starting point for fine-tuning.

- English only.
- Pretrained on a limited token budget, so expect weak factual recall and reasoning.
- It can produce incorrect, biased, or offensive text, and may reproduce content from its training data. The dataset applies automated redaction of secrets and personal data, but this is not a guarantee.
- Not suitable for deployment without further evaluation and safety work.

## How to use

The architecture is shipped as custom code, so loading requires `trust_remote_code=True`. Review the Python files in the repository before enabling it.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{{repo_id}}"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)

inputs = tokenizer("The history of", return_tensors="pt")
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=64, do_sample=True, temperature=0.8, top_k=200)
print(tokenizer.decode(output[0]))
```

## License

The training code is licensed under the Apache License, Version 2.0. Dataset, tokenizer, and weight rights remain governed by their upstream sources; this card does not grant additional rights.
