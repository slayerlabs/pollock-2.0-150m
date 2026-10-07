# Converting a checkpoint to Hugging Face Transformers

Training writes native checkpoints (`ckpt-*.pt`). `tools/convert_pollock_checkpoint.py`
turns one into a directory that loads with `AutoModelForCausalLM` and
`AutoTokenizer`:

```sh
python tools/convert_pollock_checkpoint.py \
  out-500m-screen/ckpt-latest.pt \
  tokenizer/gollem-v5-49152-v2/tokenizer.json \
  hf-pollock-150m \
  --repo-id <org>/<name>
```

The checkpoint is loaded with `weights_only=False`, so only convert checkpoints
you produced yourself.

## What the converter checks

- The native model must have exactly 148,673,088 parameters, and the packaged
  model must match that count.
- Every native tensor must be copied into the Transformers model; the tied
  embedding and LM head must be identical.
- Native and converted logits are compared on a seeded random batch; a maximum
  absolute difference above `1e-4` aborts the conversion.
- The tokenizer size must equal the model vocabulary (49,152).

## What it writes

| File | Content |
|---|---|
| `model.safetensors` | Weights |
| `config.json`, `generation_config.json` | `PollockConfig` and generation defaults |
| `modeling_pollock.py` | Self-contained model code, loaded with `trust_remote_code=True` |
| `tokenizer.json`, `tokenizer_config.json` | The frozen Gollem-v5 tokenizer |
| `conversion_manifest.json` | Checkpoint, tokenizer, and weights SHA-256, source step, tokens seen, verification delta |
| `README.md` | Model card rendered from [`docs/model-card.md`](model-card.md) |

## Model card

[`docs/model-card.md`](model-card.md) is the template. The converter fills the
training step, tokens seen, checkpoint and weights hashes, and the `--repo-id`
used in the usage snippet. Everything else is fixed text describing the
architecture, data, procedure, and limitations.

The card reports **no evaluation results**. Add them to the rendered
`README.md` yourself after running an evaluation, with the exact harness
command and versions used. Review the card and the `license` wording before
publishing: weight rights depend on the upstream data licenses, so the template
deliberately sets no `license` field.

## Loading

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("hf-pollock-150m")
model = AutoModelForCausalLM.from_pretrained("hf-pollock-150m", trust_remote_code=True)
```

`trust_remote_code=True` executes `modeling_pollock.py` from the directory;
read it first when loading weights from anyone else.

## Publishing

Upload the directory with the Hugging Face CLI, for example
`hf upload <org>/<name> hf-pollock-150m .` after `hf auth login`. Publishing
shares the weights publicly; do it only for checkpoints you have decided to
release.
