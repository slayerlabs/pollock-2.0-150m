# Agent Instructions

## Active project state

- The active model has 32 layers, width 576, 9 query heads, 3 KV heads, SwiGLU width 1,664, RoPE, pre-norm RMSNorm with per-head QK-norm, and a 2,048-token context.
- Tied embeddings produce exactly 148,677,184 unique trainable parameters under the 150,000,000-parameter ceiling.
- The active tokenizer is the frozen 49,152-token Gollem-v5 artifact in `tokenizer/gollem-v5-49152-v2/`.
- The active screening corpus is the portable bundle in `data/screening_500m_gollem_v5/`.
- Corpus source revision, token counts, byte sizes, and SHA-256 checksums are frozen in the bundle manifests and `screening_corpus_plan.json`.
- The active experiment is `experiments/pretrain-500m-screen.json`: one H100, 491,520 targets per update, 1,017 updates, and 499,875,840 total targets.

## Rules

- Use only the active bundle and tokenizer for screening. No external, copied, or predecessor token binaries are launch inputs.
- Run `tools/validate_screening_bundle.py` before staging or launching; any provenance, size, or hash mismatch is fatal, and so is any recipe mismatch for the frozen screen experiment.
- Start from scratch. Do not resume a checkpoint produced by another experiment or source revision.
- The bundle must remain portable across data centers; do not make screening depend on a particular network volume.
- Tracking is off by default so the repository runs without credentials. Production runs should enable Fabryka (`TRAIN_TRACKING=fabryka`) and verify the live connection first. Never expose credentials in files, logs, or chat.
- Do not provision paid resources, launch training, publish to Hugging Face, commit, or push without explicit user authorization.
