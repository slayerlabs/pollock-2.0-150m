"""Self-contained Transformers implementation of the 150M training model."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast


class PollockConfig(PretrainedConfig):
    model_type = "pollock"

    def __init__(
        self,
        vocab_size=49152,
        block_size=2048,
        n_layer=32,
        n_head=9,
        n_kv_head=3,
        n_embd=576,
        n_inner=1664,
        mlp_variant="swiglu",
        dropout=0.0,
        bias=False,
        rope_theta=10000.0,
        init_distribution="normal",
        init_std=0.02,
        init_residual_scale="gpt2",
        init_zero_attention_output=False,
        init_zero_mlp_output=False,
        tie_word_embeddings=True,
        use_cache=True,
        **kwargs,
    ):
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            use_cache=use_cache,
            **kwargs,
        )
        if n_embd % n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if n_head % n_kv_head:
            raise ValueError("n_head must be divisible by n_kv_head")
        if mlp_variant != "swiglu":
            raise ValueError("Pollock requires SwiGLU")
        if init_distribution not in {"normal", "truncated_normal"}:
            raise ValueError("init_distribution must be normal or truncated_normal")
        if init_std <= 0:
            raise ValueError("init_std must be greater than zero")
        if init_residual_scale not in {"gpt2", "none"}:
            raise ValueError("init_residual_scale must be gpt2 or none")
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.max_position_embeddings = block_size
        self.n_layer = n_layer
        self.num_hidden_layers = n_layer
        self.n_head = n_head
        self.num_attention_heads = n_head
        self.n_kv_head = n_kv_head
        self.num_key_value_heads = n_kv_head
        self.n_embd = n_embd
        self.hidden_size = n_embd
        self.init_distribution = init_distribution
        self.init_std = init_std
        self.init_residual_scale = init_residual_scale
        self.init_zero_attention_output = init_zero_attention_output
        self.init_zero_mlp_output = init_zero_mlp_output
        self.n_inner = n_inner
        self.intermediate_size = n_inner
        self.mlp_variant = mlp_variant
        self.dropout = dropout
        self.bias = bias
        self.rope_theta = rope_theta


class PollockRMSNorm(nn.Module):
    def __init__(self, ndim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, hidden_states):
        hidden = hidden_states.float()
        hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + self.eps)
        return (hidden * self.weight.float()).to(hidden_states.dtype)


def rotate_half(hidden_states):
    first, second = hidden_states.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class PollockRotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE head dimension must be even")
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, position_ids, dtype):
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.float()[None, None, :]
        angles = torch.cat((freqs, freqs), dim=-1)
        return angles.cos().to(dtype=dtype), angles.sin().to(dtype=dtype)


def apply_rotary_embedding(q, k, cos, sin):
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class PollockAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.kv_dim = self.n_kv_head * self.head_dim
        self.n_rep = self.n_head // self.n_kv_head
        self.dropout = config.dropout
        self.c_attn = nn.Linear(
            config.n_embd,
            config.n_embd + 2 * self.kv_dim,
            bias=config.bias,
        )
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.rotary = PollockRotaryEmbedding(self.head_dim, config.rope_theta)
        self.q_norm = PollockRMSNorm(self.head_dim)
        self.k_norm = PollockRMSNorm(self.head_dim)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        use_cache=False,
    ):
        batch_size, query_length, width = hidden_states.shape
        q, k, v = self.c_attn(hidden_states).split(
            (width, self.kv_dim, self.kv_dim),
            dim=2,
        )
        q = self.q_norm(q.view(batch_size, query_length, self.n_head, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(batch_size, query_length, self.n_kv_head, self.head_dim)).transpose(1, 2)
        v = v.view(batch_size, query_length, self.n_kv_head, self.head_dim).transpose(1, 2)

        cache_object = isinstance(past_key_value, Cache)
        has_legacy_past = (
            past_key_value is not None
            and not cache_object
            and past_key_value[0] is not None
        )
        if cache_object:
            past_length = past_key_value.get_seq_length(self.layer_idx)
        else:
            past_length = past_key_value[0].size(-2) if has_legacy_past else 0
        if position_ids is None:
            position_ids = torch.arange(
                past_length,
                past_length + query_length,
                device=hidden_states.device,
            )[None, :].expand(batch_size, -1)
        cos, sin = self.rotary(position_ids, q.dtype)
        q, k = apply_rotary_embedding(q, k, cos, sin)

        if cache_object and use_cache:
            k, v = past_key_value.update(k, v, self.layer_idx)
        elif has_legacy_past:
            k = torch.cat((past_key_value[0], k), dim=-2)
            v = torch.cat((past_key_value[1], v), dim=-2)
        present = past_key_value if cache_object else ((k, v) if use_cache else None)

        key_length = k.size(-2)
        if past_length == 0 and attention_mask is None:
            attn_mask = None
            is_causal = True
        else:
            query_positions = past_length + torch.arange(
                query_length,
                device=hidden_states.device,
            )
            key_positions = torch.arange(key_length, device=hidden_states.device)
            attn_mask = key_positions[None, :] <= query_positions[:, None]
            attn_mask = attn_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                if attention_mask.size(-1) != key_length:
                    raise ValueError(
                        f"attention mask length {attention_mask.size(-1)} "
                        f"does not match key length {key_length}"
                    )
                attn_mask = attn_mask & attention_mask[:, None, None, :].bool()
            is_causal = False

        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
            enable_gqa=self.n_rep > 1,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size,
            query_length,
            width,
        )
        return self.resid_dropout(self.c_proj(attended)), present


class PollockMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 2 * config.n_inner, bias=config.bias)
        self.c_proj = nn.Linear(config.n_inner, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states):
        gate, value = self.c_fc(hidden_states).chunk(2, dim=-1)
        return self.dropout(self.c_proj(F.silu(gate) * value))


class PollockBlock(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.ln_1 = PollockRMSNorm(config.n_embd)
        self.attn = PollockAttention(config, layer_idx)
        self.ln_2 = PollockRMSNorm(config.n_embd)
        self.mlp = PollockMLP(config)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        use_cache=False,
    ):
        attended, present = self.attn(
            self.ln_1(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = hidden_states + attended
        hidden_states = hidden_states + self.mlp(self.ln_2(hidden_states))
        return hidden_states, present


class PollockModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.h = nn.ModuleList([
            PollockBlock(config, layer_idx)
            for layer_idx in range(config.n_layer)
        ])
        self.ln_f = PollockRMSNorm(config.n_embd)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
    ):
        hidden_states = self.drop(self.wte(input_ids))
        cache_object = isinstance(past_key_values, Cache)
        if cache_object:
            layer_pasts = (past_key_values,) * len(self.h)
        elif past_key_values is None:
            layer_pasts = (None,) * len(self.h)
        elif len(past_key_values) != len(self.h):
            raise ValueError("past_key_values must contain one entry per layer")
        else:
            layer_pasts = past_key_values
        presents = [] if use_cache and not cache_object else None
        for block, past_key_value in zip(self.h, layer_pasts):
            hidden_states, present = block(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )
            if presents is not None:
                presents.append(present)
        return BaseModelOutputWithPast(
            last_hidden_state=self.ln_f(hidden_states),
            past_key_values=(
                past_key_values
                if use_cache and cache_object
                else (tuple(presents) if use_cache else None)
            ),
        )


class PollockPreTrainedModel(PreTrainedModel):
    config_class = PollockConfig
    base_model_prefix = "transformer"
    _no_split_modules = ["PollockBlock"]
    _supports_cache_class = False
    supports_gradient_checkpointing = False

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            self._initialize_tensor(module.weight, self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            self._initialize_tensor(module.weight, self.config.init_std)

    def _initialize_tensor(self, tensor, std):
        if self.config.init_distribution == "normal":
            nn.init.normal_(tensor, mean=0.0, std=std)
        else:
            nn.init.trunc_normal_(
                tensor,
                mean=0.0,
                std=std,
                a=-2 * std,
                b=2 * std,
            )


class PollockForCausalLM(PollockPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = PollockModel(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.post_init()
        self.tie_weights()
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                residual_std = config.init_std
                if config.init_residual_scale == "gpt2":
                    residual_std /= math.sqrt(2 * config.n_layer)
                self._initialize_tensor(parameter, residual_std)
        for block in self.transformer.h:
            if config.init_zero_attention_output:
                nn.init.zeros_(block.attn.c_proj.weight)
            if config.init_zero_mlp_output:
                nn.init.zeros_(block.mlp.c_proj.weight)

    def get_input_embeddings(self):
        return self.transformer.wte

    def set_input_embeddings(self, value):
        self.transformer.wte = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        labels=None,
        use_cache=None,
        return_dict=None,
        **kwargs,
    ):
        del kwargs
        use_cache = True if use_cache is None else use_cache
        return_dict = self.config.return_dict if return_dict is None else return_dict
        outputs = self.transformer(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        if not return_dict:
            output = (logits, outputs.past_key_values)
            return ((loss,) + output) if loss is not None else output
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        **kwargs,
    ):
        if isinstance(past_key_values, Cache):
            has_past = past_key_values.get_seq_length() > 0
        else:
            has_past = (
                past_key_values is not None
                and len(past_key_values) > 0
                and past_key_values[0] is not None
                and past_key_values[0][0] is not None
            )
        if has_past:
            input_ids = input_ids[:, -1:]
        position_ids = kwargs.get("position_ids")
        if position_ids is None:
            if attention_mask is None:
                if isinstance(past_key_values, Cache):
                    past_length = past_key_values.get_seq_length()
                else:
                    past_length = past_key_values[0][0].size(-2) if has_past else 0
                position_ids = torch.arange(
                    past_length,
                    past_length + input_ids.size(1),
                    device=input_ids.device,
                )[None, :].expand(input_ids.size(0), -1)
            else:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 0)
        if has_past:
            position_ids = position_ids[:, -input_ids.size(1):]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),
        }

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        if isinstance(past_key_values, Cache):
            past_key_values.reorder_cache(beam_idx)
            return past_key_values
        return tuple(
            tuple(state.index_select(0, beam_idx.to(state.device)) for state in layer)
            for layer in past_key_values
        )
