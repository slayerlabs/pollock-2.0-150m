# Proposed changes

Candidates for the architecture and training pipeline that are not adopted yet. The architecture candidates were left out of the current design (pre-norm RMSNorm, per-head QK-norm, RoPE, GQA, SwiGLU, tied embeddings) because they are not yet broad consensus. Each one should be screened on its own against the current baseline before adoption: a 2026 replication found that most post-2021 Transformer modifications do not transfer at 1-3B parameters once a multi-seed noise floor is measured ([arXiv 2605.20798](https://arxiv.org/abs/2605.20798)).

Parameter figures are relative to the current 148,677,184 parameters and the 150,000,000 ceiling.

## Attention output gating

- **Change:** multiply the SDPA output by a head-specific sigmoid gate before `c_proj`: `Y' = Y * sigmoid(X W_g)`, where `X` is the block's pre-normalized input.
- **Evidence:** the paper compares over 30 variants (15B MoE and 1.7B dense models, 3.5T tokens) and finds that gating the SDPA output elementwise works best. It improves stability, tolerates larger learning rates, and removes the attention sink. Headwise gating (one score per head) adds very few parameters and still delivers substantial gains. NeurIPS 2025 Best Paper; shipped in Qwen3-Next.
- **Budget:**
  - Elementwise gate: a 576 x 576 matrix per layer, +10,616,832 in total, giving 159,294,016. That breaks the ceiling. Cutting the SwiGLU width from 1,664 to 1,472 pays for it exactly (total stays 148,677,184); 29 layers instead of 32 gives 147,014,464.
  - Headwise gate: 576 x 9 per layer, +165,888 in total, giving 148,843,072. Fits as is.
- **Fit:** the gate matrix is 2-D under `transformer.h.`, so Muon picks it up automatically. Neither the Llama nor the Qwen3 dense layout has this gate, so the Transformers export would still need `modeling_pollock.py` and `trust_remote_code`.
- **Papers:**
  - Qiu et al., *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free* — [arXiv 2505.06708](https://arxiv.org/abs/2505.06708), code: [qiuzh20/gated_attention](https://github.com/qiuzh20/gated_attention)

## LayerNorm depth scaling

- **Change:** scale the output of each pre-norm in layer `l` (1-indexed) by `1/sqrt(l)`. This works the same way for RMSNorm.
- **Evidence:** with pre-norm, output variance grows with depth, so deep layers drift toward identity ("Curse of Depth"). The paper tests 130M to 7B parameters and reports lower loss than plain pre-norm. The authors recommend removing scaled initialization when using it. NeurIPS 2025.
- **Fit:**
  - No new parameters. The factor is a per-layer constant, so it can be folded into the RMSNorm gains at export time; the Transformers layout does not change.
  - Keep it as an explicit multiplier during training. Folding it into the gains would change their effective learning rate.
  - Set `initialization.residual_scaling` to `none` together with it. The active recipe already zero-initializes `c_proj`, which overrides scaled initialization on those weights.
  - Its interaction with Muon and zero-initialized outputs is untested here.
- **Papers:**
  - Sun et al., *The Curse of Depth in Large Language Models* — [arXiv 2502.05795](https://arxiv.org/abs/2502.05795), code: [lmsdss/LayerNorm-Scaling](https://github.com/lmsdss/LayerNorm-Scaling)
  - Related: Li et al., *Mix-LN: Unleashing the Power of Deeper Layers by Combining Pre-LN and Post-LN* — [arXiv 2412.13795](https://arxiv.org/abs/2412.13795)
  - Related: Wang et al., *DeepNet: Scaling Transformers to 1,000 Layers* — [arXiv 2203.00555](https://arxiv.org/abs/2203.00555)

## Experimental: larger RoPE base

- **Change:** raise `rope_theta` from 10,000. Llama 3 and OLMo 2 use 500,000.
- **Evidence:** Llama 3 raised the base to 500,000 to support longer contexts, citing Xiong et al., who showed that value works up to 32,768 tokens. The RoPE base also sets a lower bound on the context length a model can actually use.
- **Fit:** no parameter cost. The benefit at a 2,048-token context is unproven. The alternative is to keep 10,000 for pretraining and raise the base only during a later long-context stage (adjusted base frequency, Xiong et al.).
- **Papers:**
  - Xiong et al., *Effective Long-Context Scaling of Foundation Models* — [arXiv 2309.16039](https://arxiv.org/abs/2309.16039)
  - Liu et al., *Scaling Laws of RoPE-based Extrapolation* — [arXiv 2310.05209](https://arxiv.org/abs/2310.05209)
  - Men et al., *Base of RoPE Bounds Context Length* — [arXiv 2405.14591](https://arxiv.org/abs/2405.14591)
  - *The Llama 3 Herd of Models* — [arXiv 2407.21783](https://arxiv.org/abs/2407.21783)
  - *2 OLMo 2 Furious* — [arXiv 2501.00656](https://arxiv.org/abs/2501.00656)

## Experimental: sliding-window attention

- **Change:** some layers attend only to the last `W` tokens, interleaved with global layers:
  - Mistral 7B: every layer, `W` = 4,096, 8,192-token context.
  - Gemma 2: alternating local/global, `W` = 4,096.
  - Gemma 3: 5 local per global, `W` = 1,024.
- **Evidence:** the gain is in KV-cache size and long-context compute. Gemma 3 reports KV-cache memory overhead falling from 60% (global only) to under 15% with 1:3 and a 1,024-token window.
- **Fit:**
  - Little to gain at a 2,048-token context.
  - SDPA's `is_causal` path cannot express a window. It needs FlexAttention or FlashAttention's `window_size`; a dense `attn_mask` loses the flash kernel.
  - The Qwen3 Transformers layout already supports per-layer sliding windows (`layer_types`, `sliding_window`).
- **Papers:**
  - Beltagy et al., *Longformer: The Long-Document Transformer* — [arXiv 2004.05150](https://arxiv.org/abs/2004.05150)
  - *Mistral 7B* — [arXiv 2310.06825](https://arxiv.org/abs/2310.06825)
  - *Gemma 2: Improving Open Language Models at a Practical Size* — [arXiv 2408.00118](https://arxiv.org/abs/2408.00118)
  - *Gemma 3 Technical Report* — [arXiv 2503.19786](https://arxiv.org/abs/2503.19786)
  - Related: Yang et al., *Rope to Nope and Back Again: A New Hybrid Attention Strategy* — [arXiv 2501.18795](https://arxiv.org/abs/2501.18795)

## z-loss

- **Change:** add an auxiliary loss `coef * log(Z)^2` on the output softmax normalizer. PaLM uses `1e-4`.
- **Evidence:**
  - PaLM found it increases training stability.
  - Wortsman et al. show that qk-layernorm and z-loss together reduce learning-rate sensitivity, and that z-loss mitigates output-logit divergence.
  - OLMo 2 adopts it for stability.
- **Fit:**
  - It covers the remaining gap: QK-norm bounds the attention logits, but nothing bounds the output logits.
  - Dense path: add the term in `GPT.forward`. Fused path: Liger's `LigerFusedLinearCrossEntropyLoss` supports it through `lse_square_scale` and `return_z_loss`.
  - Log cross-entropy and z-loss separately so validation loss stays comparable with earlier runs.
- **Papers:**
  - Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways* — [arXiv 2204.02311](https://arxiv.org/abs/2204.02311)
  - Wortsman et al., *Small-scale proxies for large-scale Transformer training instabilities* — [arXiv 2309.14322](https://arxiv.org/abs/2309.14322)
  - *2 OLMo 2 Furious* — [arXiv 2501.00656](https://arxiv.org/abs/2501.00656)

## Logit soft-capping

- **Change:** `logits = c * tanh(logits / c)`. Gemma 2 uses `c` = 50 on attention logits and 30 on the final logits.
- **Evidence:** Gemma 3 replaced Gemma 2's soft-capping with QK-norm.
- **Fit:**
  - Attention soft-capping is redundant now that QK-norm is in place.
  - Only the final-logit cap remains a candidate, and it overlaps with z-loss. Pick at most one of the two.
  - Liger's fused loss supports it through `softcap`.
- **Papers:**
  - *Gemma 2: Improving Open Language Models at a Practical Size* — [arXiv 2408.00118](https://arxiv.org/abs/2408.00118)
  - *Gemma 3 Technical Report* — [arXiv 2503.19786](https://arxiv.org/abs/2503.19786)

## Cross-document attention masking

- **Change:** tokens attend only within their own document. The corpus separates documents with `<|endoftext|>` (id 0).
- **Evidence:**
  - Llama 3 uses this mask. It reports limited impact in standard pre-training, but finds it important for continued pre-training on very long sequences.
  - Zhao et al. find that intra-document causal masking removes distracting context from earlier documents and improves language modelling and downstream results.
- **Fit:**
  - SDPA's `is_causal` path cannot express it. It needs FlexAttention with a document mask or FlashAttention varlen (`cu_seqlens`).
  - The loader must emit document boundaries.
  - Decide whether RoPE positions reset at each document.
  - Validation loss is not directly comparable with unmasked baseline runs.
- **Papers:**
  - *The Llama 3 Herd of Models* — [arXiv 2407.21783](https://arxiv.org/abs/2407.21783)
  - Zhao et al., *Analysing The Impact of Sequence Composition on Language Model Pre-Training* — [arXiv 2402.13991](https://arxiv.org/abs/2402.13991)
  - Related (packing): Ding et al., *Fewer Truncations Improve Language Modeling* — [arXiv 2404.10830](https://arxiv.org/abs/2404.10830)

## Chat data handling (supervised fine-tuning)

- **Current state:**
  - Pollock is a base model only, and the pretraining bundle has no chat data. `<|im_start|>` (1) and `<|im_end|>` (2) occur 0 times in `train.bin` and `val.bin`.
  - The Transformers export has no chat template.
- **Change:**
  - Add a supervised fine-tuning (SFT) stage that starts from a finished pretraining checkpoint.
  - The pretraining screen stays unchanged.
- **Format:**
  - Use ChatML, the template used by SmolLM2 and Qwen3. Pollock's tokenizer already reserves the same IDs as SmolLM2 (`<|endoftext|>` 0, `<|im_start|>` 1, `<|im_end|>` 2).
  - A conversation renders as `<|endoftext|>`, then `<|im_start|>{role}\n{content}<|im_end|>\n` for each message. The leading `<|endoftext|>` marks a document start, as it does in pretraining.
  - No default system prompt is injected. SmolLM2's template injects one, which bakes a fixed identity into every training example.
  - Loss is computed on assistant content and its closing `<|im_end|>` only, so the model learns to stop.
  - System and user turns, the `<|im_start|>assistant\n` header, and the newline after `<|im_end|>` get target `-1` (excluded from the loss).
  - The mask is derived from character offsets of the whole rendered string, so BPE merges at turn boundaries cannot shift it.
  - Ablation to screen: loss on all tokens. Shi et al. find loss over instructions helps most with long instructions and brief outputs, or with few training examples.
  - Conversations longer than 2,048 tokens after rendering are dropped, not truncated. A truncated answer has no `<|im_end|>` and teaches the model not to stop. The builder records how many were dropped.
- **Data:**
  - SFT: `HuggingFaceTB/smol-smoltalk` at revision `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`, Apache-2.0, `messages` column.
    - Splits: 460,341 `train` and 24,229 `test` conversations.
    - It is SmolTalk without function calling and without the hard MagPie-Ultra examples. SmolLM2-135M/360M were tuned on it, and nanochat's SFT uses it too.
  - Optional preference stage: `HuggingFaceH4/ultrafeedback_binarized` at revision `3949bf5f8c17c394422ccfab0c31ea9c20bdeb85`, MIT.
    - Splits: 61,135 `train_prefs` and 2,000 `test_prefs` pairs.
    - SmolLM2's recipe trains on both splits; here `test_prefs` stays held out for evaluation.
- **Bundle:**
  - A new frozen bundle `data/sft_smol_smoltalk_gollem_v5/`, built by `tools/data_prep/build_sft_bundle.py`.
  - Same rules as the pretraining bundle: pinned revision, a manifest with counts and SHA-256, validation before use.
  - Train comes from `train` and validation from `test`. Files:
    - `train.bin`, `val.bin`: rendered conversations back to back, little-endian uint16.
    - `train_mask.bin`, `val_mask.bin`: uint8, 1 where the token is a trained target.
    - `train_index.bin`, `val_index.bin`: int64 start offset of each conversation.
- **Training:**
  - **Loader:** a new loader packs whole conversations into 2,048-token rows by best fit, as nanochat's SFT loader does.
    - The remainder of a row is padded with `<|endoftext|>` and target `-1`; a conversation is never split or cropped.
    - Order is reshuffled every epoch with a fixed seed, and resume is exact from a cursor, like `SequentialTokenLoader`.
  - **`train.py`:** a `data_format` switch (`stream` or `conversations`).
    - The loss is normalized by trained targets only, which the `-1` targets already provide.
    - Validation loss and bits per byte therefore cover assistant tokens only.
  - **Experiment:** a new file `experiments/sft-smol-smoltalk.json` with `initialization.source: "checkpoint"`; weights-only initialization already exists. `AGENTS.md`'s start-from-scratch rule is written for the screen and needs an explicit exception for this stage.
  - **Optimizer:** keep Muon + AdamW. Moonshot report suboptimal results for "models pretrained with AdamW when fine-tuned with Muon, and vice versa".
  - **Hyperparameters:** start from SmolLM2's small-model SFT config: 2 epochs, 10% warmup, cosine decay. Use the paper's SFT global batch of 128 sequences.
    - Its AdamW learning rate of 1e-3 does not carry over to Muon. Choose Pollock's learning rates with a short sweep on held-out loss.
    - SmolLM2 used 8,192-token sequences; Pollock packs to 2,048.
- **Preference stage (optional, after SFT shows value):** DPO on UltraFeedback with SmolLM2's settings: beta 0.5, learning rate 1e-6, 2 epochs, maximum length 1,024, maximum prompt 512. It needs a frozen reference model and a pair loader.
- **Export and use:**
  - One renderer module (`chat_format.py`) is shared by the bundle builder and `sample.py`.
  - A test checks it against the exported Jinja template, so the training and inference formats cannot drift apart.
  - `tools/convert_pollock_checkpoint.py --chat` writes:
    - the ChatML `chat_template`, with no default system prompt;
    - the tokenizer `eos_token` `<|im_end|>`;
    - `generation_config.eos_token_id` `[2, 0]`.
    SmolLM2-Instruct and Qwen3 both use `<|im_end|>` as the end-of-sequence token.
  - `sample.py` renders prompts with the template and stops at `<|im_end|>`.
- **Evaluation:**
  - Held-out smol-smoltalk loss and bits per byte on assistant tokens.
  - `lm_eval --tasks ifeval --apply_chat_template`. IFEval is part of SmolLM2's instruct evaluation.
  - Re-run the existing base release benchmarks on the SFT model to catch forgetting.
- **Papers and sources:**
  - Allal et al., *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model* — [arXiv 2502.02737](https://arxiv.org/abs/2502.02737). SFT/DPO recipes: [alignment-handbook `recipes/smollm2`](https://github.com/huggingface/alignment-handbook/tree/main/recipes/smollm2)
  - Datasets: [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)
  - nanochat SFT loader: [`scripts/chat_sft.py`](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/chat_sft.py)
  - Liu et al., *Muon is Scalable for LLM Training* — [arXiv 2502.16982](https://arxiv.org/abs/2502.16982)
  - Shi et al., *Instruction Tuning With Loss Over Instructions* — [arXiv 2405.14394](https://arxiv.org/abs/2405.14394)
  - Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* — [arXiv 2305.18290](https://arxiv.org/abs/2305.18290)
  - Zhou et al., *Instruction-Following Evaluation for Large Language Models* — [arXiv 2311.07911](https://arxiv.org/abs/2311.07911)
