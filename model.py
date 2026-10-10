"""Native Pollock decoder: pre-norm RMSNorm, QK-norm, RoPE, GQA, and SwiGLU."""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

NORM_EPS = 1e-6


class RMSNorm(nn.Module):
    """RMSNorm with a learned gain; statistics are computed in float32."""

    def __init__(self, ndim, eps=NORM_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, input):
        hidden = input.float()
        hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + self.eps)
        return (hidden * self.weight.float()).to(input.dtype)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE head dimension must be even")
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, positions, dtype):
        freqs = torch.outer(positions.float(), self.inv_freq.float())
        angles = torch.cat((freqs, freqs), dim=-1)
        return angles.cos().to(dtype=dtype), angles.sin().to(dtype=dtype)


def apply_rotary_embedding(q, k, cos, sin):
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head or config.n_head
        if self.n_head % self.n_kv_head:
            raise ValueError("n_head must be divisible by n_kv_head")
        self.head_dim = config.n_embd // config.n_head
        self.kv_dim = self.n_kv_head * self.head_dim
        self.n_rep = self.n_head // self.n_kv_head
        self.c_attn = nn.Linear(
            config.n_embd,
            config.n_embd + 2 * self.kv_dim,
            bias=config.bias,
        )
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.rotary = RotaryEmbedding(self.head_dim, config.rope_theta)
        # QK-norm: per-head RMSNorm on queries and keys before RoPE bounds attention logits.
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x, positions=None, cos=None, sin=None):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        q, k, v = self.c_attn(x).split((C, self.kv_dim, self.kv_dim), dim=2)
        q = self.q_norm(q.view(B, T, self.n_head, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.n_kv_head, self.head_dim)).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if cos is None:
            if positions is None:
                positions = torch.arange(T, device=x.device)
            cos, sin = self.rotary(positions, q.dtype)
        q, k = apply_rotary_embedding(q, k, cos, sin)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels; GQA handled natively
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True, enable_gqa=self.n_rep > 1)
        else:
            # manual implementation of attention
            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        n_inner = config.n_inner or 4 * config.n_embd
        self.mlp_variant = config.mlp_variant
        if self.mlp_variant == 'gelu':
            c_fc_out = n_inner
            self.gelu = nn.GELU()
        elif self.mlp_variant == 'swiglu':
            c_fc_out = 2 * n_inner
        else:
            raise ValueError(f"unknown MLP variant: {self.mlp_variant!r}")
        self.c_fc    = nn.Linear(config.n_embd, c_fc_out, bias=config.bias)
        self.c_proj  = nn.Linear(n_inner, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        if self.mlp_variant == 'swiglu':
            gate, value = x.chunk(2, dim=-1)
            x = F.silu(gate) * value
        else:
            x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, positions=None, cos=None, sin=None):
        x = x + self.attn(self.ln_1(x), positions=positions, cos=cos, sin=sin)
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: int | None = None
    n_embd: int = 768
    n_inner: int | None = None
    mlp_variant: str = 'gelu'
    dropout: float = 0.0
    bias: bool = True # bias in Linear layers; normalization layers never carry a bias
    rope_theta: float = 10000.0
    init_distribution: str = 'normal'
    init_std: float = 0.02
    init_residual_scale: str = 'gpt2'
    init_zero_attention_output: bool = False
    init_zero_mlp_output: bool = False
    use_fused_cross_entropy: bool = False

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        assert config.n_embd % config.n_head == 0
        if config.n_kv_head is None:
            config.n_kv_head = config.n_head
        if config.n_head % config.n_kv_head:
            raise ValueError("n_head must be divisible by n_kv_head")
        if config.init_distribution not in {'normal', 'truncated_normal'}:
            raise ValueError("init_distribution must be normal or truncated_normal")
        if config.init_std <= 0:
            raise ValueError("init_std must be greater than zero")
        if config.init_residual_scale not in {'gpt2', 'none'}:
            raise ValueError("init_residual_scale must be gpt2 or none")
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = RMSNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self._fused_ce_loss = None
        self._fused_ce_loss_sum = None
        if config.use_fused_cross_entropy:
            try:
                from liger_kernel.transformers.fused_linear_cross_entropy import (
                    LigerFusedLinearCrossEntropyLoss,
                )
            except ImportError as exc:
                raise ImportError(
                    "use_fused_cross_entropy=True requires the 'liger-kernel' "
                    "package (pip install liger-kernel)"
                ) from exc
            self._fused_ce_loss = LigerFusedLinearCrossEntropyLoss(
                ignore_index=-1, reduction='mean',
            )
            self._fused_ce_loss_sum = LigerFusedLinearCrossEntropyLoss(
                ignore_index=-1, reduction='sum',
            )
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                residual_std = config.init_std
                if config.init_residual_scale == 'gpt2':
                    residual_std /= math.sqrt(2 * config.n_layer)
                self._initialize_tensor(p, residual_std)
        for block in self.transformer.h:
            if config.init_zero_attention_output:
                nn.init.zeros_(block.attn.c_proj.weight)
            if config.init_zero_mlp_output:
                nn.init.zeros_(block.mlp.c_proj.weight)

        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=True):
        """Return unique trainable parameters, including the tied token matrix."""
        return sum(p.numel() for p in self.parameters())

    def validate_num_params(self, max_params):
        total = self.get_num_params(non_embedding=False)
        if total > max_params:
            raise ValueError(
                f"model has {total:,} parameters, exceeding the "
                f"{max_params:,} parameter ceiling"
            )
        return total

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            self._initialize_tensor(module.weight, self.config.init_std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            self._initialize_tensor(module.weight, self.config.init_std)

    def _initialize_tensor(self, tensor, std):
        if self.config.init_distribution == 'normal':
            torch.nn.init.normal_(tensor, mean=0.0, std=std)
        else:
            torch.nn.init.trunc_normal_(
                tensor,
                mean=0.0,
                std=std,
                a=-2 * std,
                b=2 * std,
            )

    def forward(self, idx, targets=None, loss_reduction='mean'):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx)
        x = self.transformer.drop(tok_emb)
        if torch.is_autocast_enabled(device.type):
            rope_dtype = torch.get_autocast_dtype(device.type)
        else:
            rope_dtype = x.dtype
        cos, sin = self.transformer.h[0].attn.rotary(pos, rope_dtype)
        for block in self.transformer.h:
            x = block(x, positions=pos, cos=cos, sin=sin)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            if self.config.use_fused_cross_entropy:
                if loss_reduction not in ('mean', 'sum'):
                    raise ValueError(
                        f"use_fused_cross_entropy only supports loss_reduction in "
                        f"('mean', 'sum'), got {loss_reduction!r}"
                    )
                loss_fn = (
                    self._fused_ce_loss if loss_reduction == 'mean' else self._fused_ce_loss_sum
                )
                loss = loss_fn(self.lm_head.weight, x.view(-1, x.size(-1)), targets.view(-1))
                logits = None
            else:
                logits = self.lm_head(x)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    targets.view(-1),
                    ignore_index=-1,
                    reduction=loss_reduction,
                )
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None
        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. a trained model may later run with a smaller context window
        # than it was configured with
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    def configure_optimizers(self, adamw_weight_decay, learning_rate, betas, device_type,
                             muon_learning_rate=0.02, muon_weight_decay=0.01,
                             muon_momentum=0.95, muon_adjust_lr_fn='original'):
        if not hasattr(torch.optim, 'Muon'):
            raise RuntimeError(
                "this training configuration requires torch.optim.Muon support"
            )

        # Start with all candidate parameters. Weight tying means the token
        # embedding / LM head parameter appears only once here.
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

        # Muon is defined only for hidden projection matrices. Embeddings,
        # the tied output head, normalization gains, and biases stay on AdamW.
        muon_params = [
            p for n, p in param_dict.items()
            if n.startswith('transformer.h.') and p.dim() == 2
        ]
        adamw_params = [
            p for n, p in param_dict.items()
            if not (n.startswith('transformer.h.') and p.dim() == 2)
        ]
        adamw_decay_params = [p for p in adamw_params if p.dim() >= 2]
        adamw_nodecay_params = [p for p in adamw_params if p.dim() < 2]

        all_ids = {id(p) for p in param_dict.values()}
        optimizer_ids = [id(p) for p in muon_params + adamw_params]
        if len(optimizer_ids) != len(set(optimizer_ids)):
            raise ValueError("a parameter was assigned to more than one optimizer")
        if set(optimizer_ids) != all_ids:
            raise ValueError("optimizer partition does not cover every trainable parameter")
        if not muon_params:
            raise ValueError("Muon parameter group must not be empty")
        if not adamw_params:
            raise ValueError("auxiliary AdamW parameter group must not be empty")

        adamw_groups = [
            {'params': adamw_decay_params, 'weight_decay': adamw_weight_decay},
            {'params': adamw_nodecay_params, 'weight_decay': 0.0},
        ]

        num_muon_params = sum(p.numel() for p in muon_params)
        num_adamw_params = sum(p.numel() for p in adamw_params)
        print(f"Muon: {len(muon_params)} tensors, {num_muon_params:,} parameters")
        print(f"auxiliary AdamW: {len(adamw_params)} tensors, {num_adamw_params:,} parameters")

        muon = torch.optim.Muon(
            muon_params,
            lr=muon_learning_rate,
            weight_decay=muon_weight_decay,
            momentum=muon_momentum,
            nesterov=True,
            ns_steps=5,
            adjust_lr_fn=muon_adjust_lr_fn,
        )

        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        adamw = torch.optim.AdamW(
            adamw_groups,
            lr=learning_rate,
            betas=betas,
            **extra_args,
        )
        print(f"using fused auxiliary AdamW: {use_fused}")

        return {'muon': muon, 'adamw': adamw}

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
