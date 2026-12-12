# Pollock 2.0 150M

**Pollock 2.0** is a 148,677,184-parameter RMSNorm/QK-norm/RoPE/GQA/SwiGLU language model, trained from scratch as part of the research experiments of **[Fabryka AI](https://fabryka.ai/)** (formerly Slayer Lab; Hugging Face: [SlayerLab](https://huggingface.co/SlayerLab)). This repository holds the model, the training recipe, and the tooling to reproduce a 500M-target-token screening run on one NVIDIA H100.

## Model

| Setting | Value |
|---|---:|
| Unique trainable parameters | 148,677,184 |
| Parameter ceiling | 150,000,000 |
| Transformer layers | 32 |
| Width | 576 |
| Query / KV heads | 9 / 3 |
| Head dimension | 64 |
| SwiGLU width | 1,664 |
| Context | 2,048 tokens |
| Vocabulary | 49,152, tied input/output embeddings |
| Position encoding | RoPE, theta 10,000 |
| Normalization | pre-norm RMSNorm; per-head QK-norm before RoPE |
| Linear biases | disabled |

The architecture is defined by the versioned spec [`models/pollock-150m.json`](models/pollock-150m.json), which `config/train_pollock.py` references through `model_spec`. Select another spec with `--model_spec=models/<name>.json`; the training recipe (`experiments/*.json`) is independent of it. Specs are validated strictly (exact keys, head geometry, RoPE-compatible head dimension), and their SHA-256 is recorded in each checkpoint's config.

## Frozen screening inputs

Tokenizer:

- artifact: `tokenizer/gollem-v5-49152-v2/tokenizer.json`
- SHA-256: `bb96bcd6f0113dada708888d7c74f3327f6e7057268447993287bced04880984`
- special token IDs: `<|endoftext|>` 0, `<|im_start|>` 1, `<|im_end|>` 2
- recipe revision: `SlayerLab/gollem-v5-ckpts@2a8d44e6a48e6966d1341c65a4e707b84f80f8ec`

Portable corpus bundle: `data/screening_500m_gollem_v5/`

- source: `SlayerLab/minimal-en-corpus-2.5b-v2@49916cc28d24a2fcb3f48c28bd422b74c83b2390`
- `train.bin`: 499,875,841 tokens, 999,751,682 bytes, SHA-256 `80fafac4ff60a2e2ae6fd8ec34ea484f2189b7a0b32a2e0163b56c665af0e666`
- `val.bin`: 4,375,762 tokens, 8,751,524 bytes, SHA-256 `f7d482b4ca25c2d7431c81303a2a803c39acaceaa5ae8171803a77db92e839f9`
- provenance: `manifest.json` and `assets_manifest.json`
- verification receipt: `verification.json`

The extra training token is required by next-token shifting: 499,875,841 stored tokens provide exactly 499,875,840 training targets.

### Building the bundle

`train.bin` and `val.bin` are not stored in git. Rebuild them from the pinned Parquet text (needs `huggingface_hub`, `pyarrow`, `tokenizers`; about 2 GB of downloads and roughly 10 minutes on a 10-core machine):

```sh
python tools/data_prep/build_screening_bundle.py
```

The tool streams `train/` shards in order, tokenizes every document with the frozen tokenizer, appends `<|endoftext|>` after each, cuts the training stream at exactly 499,875,841 tokens, and tokenizes the whole validation split. Each shard is checked against its pinned SHA-256, and both binaries must match the hashes in `manifest.json` before they are written. A rebuild from the pinned revision reproduces the published hashes byte for byte. Use `--bundle DIR` for another location (it must contain `manifest.json`) or `--source-dir` for an already downloaded export. Build scripts live under `tools/data_prep/`, separate from runtime tooling.

## Frozen screening recipe

Source of truth: `experiments/pretrain-500m-screen.json` plus `screening_corpus_plan.json`.

| Setting | Value |
|---|---:|
| GPU world size | 1 |
| Required GPU family | NVIDIA H100 |
| Micro-batch | 6 sequences |
| Sequence length | 2,048 |
| Gradient accumulation | 40 micro-steps |
| Targets per optimizer update | 491,520 |
| Optimizer updates | 1,017 |
| Training targets | 499,875,840 |
| Initialization | scratch, seed 1337 |
| Schedule | WSD, 100-update warmup, final 20% decay |
| Checkpoints retained | 1 |

Each evaluation reports loss in nats per token and bits per byte (`val bpb`). Bits per byte divides the summed loss by the UTF-8 byte length of the target text; special tokens are excluded. It does not depend on the tokenizer, so runs with different tokenizers, or other models such as nanochat, can be compared on it.

## Verification

Verify every binary, tokenizer, provenance link, and experiment invariant:

```sh
python tools/validate_screening_bundle.py \
  --output data/screening_500m_gollem_v5/verification.json
```

Integrity checks (hashes, sizes, manifests, tokenizer, provenance) are fatal for every experiment. The frozen-recipe checks (plan arm, budget, one GPU, `target_tokens + 1` train tokens) apply only when `--experiment` is the plan's arm, `experiments/pretrain-500m-screen.json`; the output records this as `screen_arm`.

Run the local suite:

```sh
python -m unittest discover -s tests -v
```

Verify the parameter budget without allocating model storage:

```sh
python - <<'PY'
import torch
from model import GPT, GPTConfig

with torch.device("meta"):
    model = GPT(GPTConfig(
        block_size=2048,
        vocab_size=49152,
        n_layer=32,
        n_head=9,
        n_kv_head=3,
        n_embd=576,
        n_inner=1664,
        mlp_variant="swiglu",
        rope_theta=10000.0,
        dropout=0.0,
        bias=False,
    ))
assert model.validate_num_params(150_000_000) == 148_673_088
PY
```

### Corpus location

`train.bin`, `val.bin`, `tokenizer/tokenizer.json`, and `manifest.json` are resolved relative to `data_dir`, so one argument relocates the whole bundle:

```sh
python tools/validate_screening_bundle.py --data-dir /mnt/disk/screening_500m_gollem_v5
python train.py config/train_pollock.py \
  --experiment=experiments/pretrain-500m-screen.json \
  --data_dir=/mnt/disk/screening_500m_gollem_v5
```

With the launcher, set `TRAIN_DATA_DIR` instead. At startup `train.py` verifies the SHA-256 of `train.bin`, `val.bin`, and the tokenizer against the pinned values and the bundle manifest, and (unless `--verify_token_ids=False`) that every stored token ID is below the model's `vocab_size`. Passing a different corpus also requires overriding `expected_*_sha256`, `expected_*_tokens`, and `dataset_revision`, or clearing them to disable the corresponding check.

## Checkpoints

Experiment schema version 3 adds a `checkpoint` block:

```json
"checkpoint": {"interval_targets": 24576000, "keep": 2, "save_best": true}
```

- `interval_targets`: target tokens between checkpoints, an exact multiple of `targets_per_update`. `0` couples checkpoints to evaluations (`eval_interval`), the behaviour of schemas 1 and 2.
- `keep`: number of rotating `ckpt-step-XXXXXXXX.pt` snapshots (`0` disables them).
- `save_best`: with an interval, also write `ckpt-best.pt` whenever an evaluation improves validation loss (the extra save also refreshes `ckpt-latest.pt`).

`ckpt-latest.pt` is always replaced atomically, and a final checkpoint is written at the terminal state. Evaluation cadence (`eval_interval`) is independent once an interval is set. To resume from a specific snapshot instead of `ckpt-latest.pt`, pass `--init_from=resume --resume_from=out-<name>/ckpt-step-00000500.pt` (or `TRAIN_RESUME_FROM` with the launcher). The frozen screening recipe stays on schema 2.

## Portable H100 staging

Full walkthrough, environment variables, and defaults: [docs/runpod-training.md](docs/runpod-training.md).

The corpus is self-contained and does not depend on a particular network volume. Stage code to the target pod first, then transfer and re-verify the bundle with the system OpenSSH clients:

```sh
tools/stage_screening_bundle.sh root@HOST SSH_PORT /workspace/pretraining
```

The command validates locally, refuses to overwrite an existing remote bundle, copies only `data/screening_500m_gollem_v5/`, and runs the same verifier remotely.

Install the pinned CUDA 13 runtime in the staged project:

```sh
tools/bootstrap_runpod_env.sh
```

Launch (tracking is off by default; add `TRAIN_TRACKING=fabryka` to stream metrics to [Fabryka Track](docs/tracking-fabryka.md), which requires `FABRYKA_API_KEY`):

```sh
tools/launch_training.sh scratch experiments/pretrain-500m-screen.json
```

The launcher refuses to run unless the bundle hashes pass, the visible H100 count matches the experiment's `expected_world_size` (one for the frozen screen), native BF16 is available, PyTorch is `2.14.0+cu130`, `torch.optim.Muon` exists, and the storage preflight passes. With `TRAIN_TRACKING=fabryka` it also requires `FABRYKA_API_KEY`, loaded without printing it.

## Documentation

- [docs/runpod-training.md](docs/runpod-training.md): staging, bootstrap, preflight, and launch on a rented GPU pod.
- [docs/docker.md](docs/docker.md): building the training image and running it with mounted data and output volumes.
- [docs/huggingface.md](docs/huggingface.md): converting a checkpoint to Transformers and the generated model card ([template](docs/model-card.md)).
- [docs/tracking.md](docs/tracking.md): the tracking-adapter interface and how to add another backend.
- [docs/tracking-fabryka.md](docs/tracking-fabryka.md): the optional Fabryka Track adapter and credential handling.
- [docs/proposed-changes.md](docs/proposed-changes.md): candidate architecture and training-pipeline changes not yet adopted (including chat SFT), with their sources.

## Acknowledgements

The training loop, configurator, and sampling script derive from [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy (MIT). The text corpus is [`SlayerLab/minimal-en-corpus-2.5b-v2`](https://huggingface.co/datasets/SlayerLab/minimal-en-corpus-2.5b-v2).

## License

Source code is licensed under the Apache License, Version 2.0 (`LICENSE`). `NOTICE` retains the MIT copyright and permission notice of nanoGPT, from which parts of the code derive. Dataset, tokenizer, and resulting-weight rights remain governed by their upstream sources and are not granted by the source-code license.
