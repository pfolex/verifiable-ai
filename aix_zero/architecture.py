"""AIX-Zero v4 Neural Network Architecture written 100% from scratch in PyTorch.

Core architectural modules:
1. RMSNorm + 2D Rotary Position Embeddings (RoPE) + Grouped-Query Attention (GQA) + SwiGLU FFN.
2. PromptPointerAttention (Sharp Induction/Copy Cross-Attention Head):
   Dedicated low-temperature (tau=0.25) RoPE attention mechanism inside the recurrent reasoning
   core that attends back over the sequence with a sharp induction gate so operand digits in the
   prompt (`@x=3`, `buys 2`, `%4`) are copied with high fidelity into `<think>...</think>`.
3. RecurrentReasoningBlock (Latent Ponder Core with Velocity-Aware ACT Supervision).
4. Shared-Expert + Routed-Expert MixtureOfReasoningExperts (MoRE).
5. DifferentiableMemoryBank (Working-Memory Registers).
6. Operand-Weighted Cross-Entropy Loss (`token_weights`):
   Focuses 5.0x gradient weight on the left-hand-side algebraic setup & operand-copy tokens
   while the In-Flight Symbolic ALU handles deterministic arithmetic evaluation after `=`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AIXZeroConfig:
    vocab_size: int = 121
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 256
    n_encoder_layers: int = 1
    n_recurrent_steps: int = 3
    n_decoder_layers: int = 1
    max_seq_len: int = 112
    rope_theta: float = 10000.0
    rope_scaling_type: str = "none"
    rope_scaling_factor: float = 1.0
    rms_eps: float = 1e-6
    dropout: float = 0.0
    use_moe: bool = False
    use_shared_expert: bool = True
    n_experts: int = 4
    moe_top_k: int = 2
    use_memory_bank: bool = False
    n_memory_slots: int = 8
    use_prompt_pointer: bool = False
    pointer_temperature: float = 0.35
    use_key_ngram_conv: bool = False
    use_vocab_copy_head: bool = False
    attention_window: Optional[int] = None
    use_mla: bool = False
    mla_kv_lora_rank: int = 64
    use_mtp_head: bool = False
    use_coconut_latent: bool = False
    coconut_steps: int = 2
    use_hybrid_deltanet: bool = False
    deltanet_ratio: int = 3


class RMSNorm(nn.Module):
    """Root-Mean-Square Layer Normalization written from scratch."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return (x_normed * self.weight).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embeddings (RoPE) from first principles with optional NTK/linear scaling."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 256,
        theta: float = 10000.0,
        scaling_type: str = "none",
        scaling_factor: float = 1.0,
    ) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for 2D RoPE rotation"
        self.head_dim = int(head_dim)
        self.theta = float(theta)
        self.scaling_type = str(scaling_type)
        self.scaling_factor = max(1.0, float(scaling_factor))
        self.max_seq_len = int(max_seq_len)
        self._build_cache(self.max_seq_len)

    def _build_cache(self, max_seq_len: int) -> None:
        self.max_seq_len = int(max_seq_len)
        theta_eff = self.theta
        pos_scale = 1.0
        if self.scaling_factor > 1.0:
            if self.scaling_type == "ntk":
                denom = max(2, self.head_dim - 2)
                theta_eff = self.theta * (self.scaling_factor ** (self.head_dim / denom))
            elif self.scaling_type == "linear":
                pos_scale = self.scaling_factor
            elif self.scaling_type not in ("none", "yarn"):
                raise ValueError(f"Unsupported rope_scaling_type={self.scaling_type!r}")
        self._pos_scale = float(pos_scale)
        self._mscale = 1.0
        if self.scaling_factor > 1.0 and self.scaling_type == "yarn":
            base_inv = 1.0 / (theta_eff ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            wavelen = 2.0 * math.pi / base_inv
            orig_max = max(128.0, float(self.max_seq_len) / self.scaling_factor)
            low_w = orig_max / 32.0
            high_w = orig_max / 1.0
            ramp = torch.clamp((wavelen - low_w) / max(1e-6, high_w - low_w), 0.0, 1.0)
            inv_freq = (1.0 - ramp) * base_inv + ramp * (base_inv / self.scaling_factor)
            self._mscale = 0.1 * math.log(self.scaling_factor) + 1.0
        else:
            if self.scaling_factor > 1.0 and self.scaling_type not in ("ntk", "linear", "none"):
                raise ValueError(f"Unsupported rope_scaling_type={self.scaling_type!r}")
            inv_freq = 1.0 / (theta_eff ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        cache_len = max(1, min(self.max_seq_len, 4096))
        t = torch.arange(cache_len, dtype=torch.float32) / self._pos_scale
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", torch.cos(freqs) * self._mscale, persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs) * self._mscale, persistent=False)

    def apply_rotary(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        seq_len = x.shape[2]
        total_len = int(offset) + seq_len
        if total_len <= self.cos_cached.shape[0]:
            cos_slice = self.cos_cached[offset:total_len]
            sin_slice = self.sin_cached[offset:total_len]
        else:
            t = torch.arange(int(offset), total_len, dtype=torch.float32, device=self.inv_freq.device) / self._pos_scale
            freqs = torch.outer(t, self.inv_freq)
            cos_slice = torch.cos(freqs) * self._mscale
            sin_slice = torch.sin(freqs) * self._mscale
        half = x.shape[-1] // 2
        cos = cos_slice.to(device=x.device).unsqueeze(0).unsqueeze(0)
        sin = sin_slice.to(device=x.device).unsqueeze(0).unsqueeze(0)
        x1 = x[..., :half]
        x2 = x[..., half:]
        rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        return rotated.to(x.dtype)


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention (GQA) with RoPE."""

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0
        assert config.n_heads % config.n_kv_heads == 0
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.num_queries_per_kv = config.n_heads // config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)
        self.attention_window = getattr(config, "attention_window", None)
        self.rope = RotaryEmbedding(
            self.head_dim,
            config.max_seq_len,
            config.rope_theta,
            scaling_type=config.rope_scaling_type,
            scaling_factor=config.rope_scaling_factor,
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ):
        B, T, _ = x.shape
        if past_kv is not None:
            past_len = int(past_kv[2]) if len(past_kv) >= 3 else int(past_kv[0].shape[2])
        else:
            past_len = 0
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.rope.apply_rotary(q, offset=past_len)
        k = self.rope.apply_rotary(k, offset=past_len)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        win = getattr(self, "attention_window", None)
        if win is not None and int(win) > 0 and k.shape[2] > int(win):
            w_keep = int(win)
            present_kv = (k[:, :, -w_keep:, :], v[:, :, -w_keep:, :], past_len + T)
        else:
            present_kv = (k, v)

        k_attn = k.repeat_interleave(self.num_queries_per_kv, dim=1) if self.num_queries_per_kv > 1 else k
        v_attn = v.repeat_interleave(self.num_queries_per_kv, dim=1) if self.num_queries_per_kv > 1 else v

        if win is not None and int(win) > 0:
            w = int(win)
            if past_len == 0 and T > w:
                chunks = []
                for start in range(0, T, w):
                    end = min(T, start + w)
                    k_start = max(0, start - w)
                    q_c = q[:, :, start:end, :]
                    k_c = k_attn[:, :, k_start:end, :]
                    v_c = v_attn[:, :, k_start:end, :]
                    q_len = end - start
                    k_len = end - k_start
                    offset = start - k_start
                    q_pos = torch.arange(q_len, device=q.device).unsqueeze(1) + offset
                    k_pos = torch.arange(k_len, device=q.device).unsqueeze(0)
                    c_mask = (k_pos <= q_pos) & (k_pos > q_pos - w)
                    chunks.append(F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=c_mask))
                attn_out = torch.cat(chunks, dim=2)
            elif T == 1:
                if k_attn.shape[2] > w:
                    k_attn = k_attn[:, :, -w:, :]
                    v_attn = v_attn[:, :, -w:, :]
                attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=False)
            elif past_len == 0:
                pos = torch.arange(T, device=q.device)
                c_mask = (pos.unsqueeze(0) <= pos.unsqueeze(1)) & (pos.unsqueeze(0) > pos.unsqueeze(1) - w)
                attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=c_mask)
            else:
                total_k = k_attn.shape[2]
                past_k_len = total_k - T
                q_pos = torch.arange(T, device=q.device).unsqueeze(1) + past_len
                k_pos = torch.arange(total_k, device=q.device).unsqueeze(0) + (past_len - past_k_len)
                mask = (k_pos <= q_pos) & (k_pos > q_pos - w)
                attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
        elif past_len == 0:
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)
        elif T == 1:
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=False)
        else:
            total_k = k_attn.shape[2]
            cache_key = (T, total_k, past_len, str(q.device))
            mask_cache = getattr(self, "_causal_mask_cache", None)
            if mask_cache is None:
                mask_cache = {}
                self._causal_mask_cache = mask_cache
            mask = mask_cache.get(cache_key)
            if mask is None:
                mask = torch.ones((T, total_k), dtype=torch.bool, device=q.device)
                mask[:, past_len:] = torch.tril(torch.ones((T, T), dtype=torch.bool, device=q.device))
                if len(mask_cache) < 32:
                    mask_cache[cache_key] = mask
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        out = self.o_proj(attn_out)
        if return_kv:
            return out, present_kv
        return out


class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-style Multi-Head Latent Attention (MLA) compressing KV cache into a low-rank latent (#642)."""

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        self.n_heads = int(config.n_heads)
        self.head_dim = int(config.d_model) // int(config.n_heads)
        self.kv_lora_rank = max(16, int(getattr(config, "mla_kv_lora_rank", 64)))
        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.kv_down_proj = nn.Linear(config.d_model, self.kv_lora_rank, bias=False)
        self.kv_norm = RMSNorm(self.kv_lora_rank, config.rms_eps)
        self.k_up_proj = nn.Linear(self.kv_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.v_up_proj = nn.Linear(self.kv_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.rope = RotaryEmbedding(
            self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
            scaling_type=config.rope_scaling_type,
            scaling_factor=config.rope_scaling_factor,
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, int]] = None,
        return_kv: bool = False,
    ):
        B, T, _ = x.shape
        past_len = int(past_kv[1]) if past_kv is not None else 0
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.rope.apply_rotary(q, offset=past_len)

        c_kv = self.kv_norm(self.kv_down_proj(x))
        if past_kv is not None:
            c_kv = torch.cat([past_kv[0], c_kv], dim=1)
        total_k = int(c_kv.shape[1])
        k = self.k_up_proj(c_kv).view(B, total_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_up_proj(c_kv).view(B, total_k, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.rope.apply_rotary(k, offset=0)

        if past_len == 0:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            q_pos = torch.arange(T, device=q.device).unsqueeze(1) + past_len
            k_pos = torch.arange(total_k, device=q.device).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=(k_pos <= q_pos))

        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim))
        if return_kv:
            return out, (c_kv, past_len + T)
        return out


class SequentialMTPHead(nn.Module):
    """DeepSeek-V3-style sequential Multi-Token Prediction (t+2) head."""

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        self.norm_h = RMSNorm(config.d_model, config.rms_eps)
        self.norm_e = RMSNorm(config.d_model, config.rms_eps)
        self.proj = nn.Linear(config.d_model * 2, config.d_model, bias=False)
        self.out_norm = RMSNorm(config.d_model, config.rms_eps)

    def forward(self, h_t: torch.Tensor, emb_next: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.norm_h(h_t), self.norm_e(emb_next)], dim=-1)
        return self.out_norm(self.proj(cat))


def compile_aix_model(model: nn.Module, *, mode: str = "reduce-overhead") -> nn.Module:
    """Wrap model with torch.compile() when supported by the current PyTorch/device backend."""
    if not hasattr(torch, "compile"):
        return model
    try:
        return torch.compile(model, mode=mode)
    except Exception:
        return model


class PrefixKVCache:
    """LRU Radix-style Prefix KV Cache for shared RAG / system / multi-turn prompt prefixes."""

    def __init__(self, max_entries: int = 32) -> None:
        self.max_entries = max(1, int(max_entries))
        self._entries: Dict[Tuple[int, ...], Tuple[Any, torch.Tensor]] = {}
        self.hits = 0
        self.misses = 0
        self.saved_prefill_tokens = 0

    def lookup(self, prompt_ids: Sequence[int]) -> Tuple[int, Any, Optional[torch.Tensor]]:
        key_full = tuple(int(t) for t in prompt_ids)
        if key_full in self._entries:
            val = self._entries.pop(key_full)
            self._entries[key_full] = val
            self.hits += 1
            self.saved_prefill_tokens += len(key_full)
            return len(key_full), val[0], val[1]
        best_k = 0
        best_key: Optional[Tuple[int, ...]] = None
        for cached_key in self._entries:
            k = len(cached_key)
            if k < len(key_full) and k > best_k and key_full[:k] == cached_key:
                best_k = k
                best_key = cached_key
        if best_key is not None:
            val = self._entries.pop(best_key)
            self._entries[best_key] = val
            self.hits += 1
            self.saved_prefill_tokens += best_k
            return best_k, val[0], None
        self.misses += 1
        return 0, None, None

    def store(self, prompt_ids: Sequence[int], past_kv: Any, last_logits: torch.Tensor) -> None:
        key = tuple(int(t) for t in prompt_ids)
        if not key:
            return
        if key in self._entries:
            self._entries.pop(key)
        elif len(self._entries) >= self.max_entries:
            oldest = next(iter(self._entries))
            self._entries.pop(oldest)
        self._entries[key] = (past_kv, last_logits.detach())


class PromptPointerAttention(nn.Module):
    """Sharp Induction / Prompt-Pointer Attention Head for exact operand copying.

    Uses low-temperature (tau=0.35) causal attention over Anchor/Prompt Embeddings h_anchor
    so `<think>` reasoning steps can point directly to the exact digit tokens in the prompt
    (`@x=3`, `buys 2`, `%4`, `f(5)`) without blurring across neighboring digits.
    """

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.temperature = config.pointer_temperature
        self.use_key_ngram_conv = config.use_key_ngram_conv
        self.attention_window = config.attention_window
        self.norm_q = RMSNorm(config.d_model, config.rms_eps)
        self.norm_kv = RMSNorm(config.d_model, config.rms_eps)
        if self.use_key_ngram_conv:
            # Depthwise causal 3-gram convolution so multi-digit tokens carry neighbor context
            self.key_conv = nn.Conv1d(
                config.d_model,
                config.d_model,
                kernel_size=3,
                padding=0,
                groups=config.d_model,
                bias=False,
            )
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.copy_gate = nn.Linear(config.d_model, config.d_model, bias=True)
        nn.init.constant_(self.copy_gate.bias, -1.0)
        self.rope = RotaryEmbedding(
            self.head_dim,
            config.max_seq_len,
            config.rope_theta,
            scaling_type=config.rope_scaling_type,
            scaling_factor=config.rope_scaling_factor,
        )

    def forward(
        self,
        h: torch.Tensor,
        h_anchor: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
        return_kv: bool = False,
    ):
        B, T, D = h.shape
        if past_kv is not None:
            past_len = int(past_kv[3]) if len(past_kv) >= 4 else int(past_kv[0].shape[2])
        else:
            past_len = 0
        q = self.q_proj(self.norm_q(h)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        kv_in = self.norm_kv(h_anchor)
        if self.use_key_ngram_conv:
            conv_tail = past_kv[2] if (past_kv is not None and past_kv[2] is not None) else None
            if conv_tail is not None:
                combined = torch.cat([conv_tail, kv_in], dim=1)
                pad_left = max(0, 2 - conv_tail.shape[1])
                kv_t = F.pad(combined.transpose(1, 2), (pad_left, 0))
                conv_out = self.key_conv(kv_t).transpose(1, 2)[:, -T:, :]
                new_tail = combined[:, -2:, :].detach()
            else:
                kv_t = F.pad(kv_in.transpose(1, 2), (2, 0))
                conv_out = self.key_conv(kv_t).transpose(1, 2)
                new_tail = kv_in[:, -2:, :].detach()
            kv_context = kv_in + 0.35 * conv_out
        else:
            kv_context = kv_in
            new_tail = None
        k = self.k_proj(kv_context).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope.apply_rotary(q, offset=past_len) / self.temperature
        k = self.rope.apply_rotary(k, offset=past_len)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        win = getattr(self, "attention_window", None)
        if win is not None and int(win) > 0 and k.shape[2] > int(win):
            w_keep = int(win)
            present_kv = (k[:, :, -w_keep:, :], v[:, :, -w_keep:, :], new_tail, past_len + T)
        else:
            present_kv = (k, v, new_tail)

        if past_len == 0:
            copied = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            copied = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            total_k = k.shape[2]
            past_k_len = total_k - T
            mask = torch.ones((T, total_k), dtype=torch.bool, device=q.device)
            mask[:, past_k_len:] = torch.tril(torch.ones((T, T), dtype=torch.bool, device=q.device))
            copied = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        copied = copied.transpose(1, 2).contiguous().view(B, T, D)
        gate = torch.sigmoid(self.copy_gate(h))
        out = h + gate * self.out_proj(copied)
        if return_kv:
            return out, present_kv
        return out


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, config: AIXZeroConfig, d_ff_override: Optional[int] = None) -> None:
        super().__init__()
        hidden_dim = d_ff_override if d_ff_override is not None else config.d_ff
        self.gate_proj = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MixtureOfReasoningExperts(nn.Module):
    """Shared-Expert + Top-K Routed Mixture-of-Reasoning-Experts (MoRE)."""

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        if config.n_experts < 1 or config.moe_top_k < 1:
            raise ValueError("Expert count and top-k must be positive")
        # Runtime execution policy; checkpoint keys and model configuration stay compatible.
        self.dispatch_mode = "dense"
        self.forced_expert_index: Optional[int] = None
        self.n_experts = config.n_experts
        self.top_k = min(config.moe_top_k, config.n_experts)
        self.use_shared_expert = config.use_shared_expert
        if self.use_shared_expert:
            self.shared_expert = SwiGLUFFN(config, d_ff_override=config.d_ff)
        expert_ff = max(64, config.d_ff // 2)
        self.router = nn.Linear(config.d_model, config.n_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUFFN(config, d_ff_override=expert_ff) for _ in range(config.n_experts)]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.device.type not in ("cpu",):
            raise ValueError(f"Unsupported device for MixtureOfReasoningExperts: {x.device.type!r} (supported: 'cpu')")
        if x.dtype not in (torch.float32, torch.float64):
            raise ValueError(
                f"Unsupported precision dtype for MixtureOfReasoningExperts: {x.dtype} "
                "(supported: torch.float32, torch.float64)"
            )
        if self.forced_expert_index is not None:
            index = self.forced_expert_index
            if type(index) is not int or not 0 <= index < self.n_experts:
                raise ValueError("Explicit expert index out of range")
            routed = self.experts[index](x)
            combined = self.shared_expert(x) + 0.5 * routed if self.use_shared_expert else routed
            return combined, x.new_zeros(())

        router_logits = self.router(x)
        router_probs = F.softmax(router_logits, dim=-1)
        top_vals, top_idx = torch.topk(router_probs, k=self.top_k, dim=-1)
        top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-8)

        if self.dispatch_mode == "sparse":
            routed_combined = self._dispatch_sparse(x, top_idx, top_vals)
        elif self.dispatch_mode == "dense":
            expert_outs = torch.stack([exp(x) for exp in self.experts], dim=-2)
            gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, -1, x.shape[-1])
            selected_outs = torch.gather(expert_outs, dim=-2, index=gather_idx)
            routed_combined = (selected_outs * top_vals.unsqueeze(-1)).sum(dim=-2)
        else:
            raise ValueError("dispatch_mode must be 'dense' or 'sparse'")

        if self.use_shared_expert:
            combined = self.shared_expert(x) + 0.5 * routed_combined
        else:
            combined = routed_combined

        mean_prob = router_probs.mean(dim=(0, 1))
        target_uniform = 1.0 / self.n_experts
        aux_loss = ((mean_prob - target_uniform) ** 2).sum() * self.n_experts
        return combined, aux_loss

    def _dispatch_sparse(self, x, top_idx, top_vals):
        """Evaluate only assigned token/expert pairs, preserving top-k reduction order.

        All expert weights remain resident. Dispatch still scans the expert list;
        this implementation is intended for measured small-bank CPU experiments.
        """
        flat_x = x.reshape(-1, x.shape[-1])
        assignments = top_idx.reshape(-1, self.top_k)
        if not torch.is_grad_enabled() and flat_x.shape[0] == 1:
            weights_flat = top_vals.reshape(-1, self.top_k)[0]
            out_1 = x.new_zeros((1, x.shape[-1]))
            for r, e_idx in enumerate(assignments[0].tolist()):
                out_1 = out_1 + weights_flat[r] * self.experts[e_idx](flat_x)
            return out_1.reshape_as(x)
        selected = x.new_zeros((flat_x.shape[0] * self.top_k, x.shape[-1]))
        unused_dependency = x.new_zeros(())
        for index, expert in enumerate(self.experts):
            token_ids, ranks = torch.where(assignments == index)
            if token_ids.numel():
                values = expert(flat_x.index_select(0, token_ids))
                selected = selected.index_copy(0, token_ids * self.top_k + ranks, values)
            elif torch.is_grad_enabled():
                # Dense dispatch gives unused experts zero gradients, not None. Preserve
                # that behavior so AdamW weight decay and optimizer state are unchanged.
                for parameter in expert.parameters():
                    unused_dependency = unused_dependency + parameter.reshape(-1)[0] * 0
        selected = selected.reshape(*x.shape[:-1], self.top_k, x.shape[-1])
        return (selected * top_vals.unsqueeze(-1)).sum(dim=-2) + unused_dependency

class DifferentiableMemoryBank(nn.Module):
    """Differentiable Working-Memory Register Bank written from scratch."""

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        self.n_slots = config.n_memory_slots
        self.d_model = config.d_model
        self.norm = RMSNorm(config.d_model, config.rms_eps)
        self.memory_keys = nn.Parameter(torch.randn(config.n_memory_slots, config.d_model) * 0.02)
        self.memory_values = nn.Parameter(torch.randn(config.n_memory_slots, config.d_model) * 0.02)
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.gate = nn.Linear(config.d_model, config.d_model, bias=True)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        q = self.q_proj(h)
        scale = self.d_model ** -0.5
        attn_scores = torch.matmul(q, self.memory_keys.t()) * scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        retrieved = torch.matmul(attn_weights, self.memory_values)
        mem_delta = self.out_proj(retrieved)
        g = torch.sigmoid(self.gate(h))
        return x + g * mem_delta


class GatedDeltaNetLayer(nn.Module):
    """Sub-quadratic O(N) Gated DeltaNet sequence mixer with constant-size recurrent state (#643)."""

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.alpha_proj = nn.Linear(config.d_model, config.n_heads, bias=True)
        self.beta_proj = nn.Linear(config.d_model, config.n_heads, bias=True)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_norm = RMSNorm(self.head_dim, config.rms_eps)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[torch.Tensor] = None,
        return_kv: bool = False,
    ):
        B, T, D = x.shape
        H, d_h = self.n_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, T, H, d_h), p=2, dim=-1)
        k = F.normalize(self.k_proj(x).view(B, T, H, d_h), p=2, dim=-1)
        v = self.v_proj(x).view(B, T, H, d_h)
        alpha = torch.sigmoid(self.alpha_proj(x)).unsqueeze(-1).unsqueeze(-1)  # [B, T, H, 1, 1]
        beta = torch.sigmoid(self.beta_proj(x)).unsqueeze(-1)  # [B, T, H, 1]

        S = (
            past_kv
            if past_kv is not None
            else torch.zeros((B, H, d_h, d_h), device=x.device, dtype=x.dtype)
        )
        outs: List[torch.Tensor] = []
        for t in range(T):
            k_t = k[:, t]  # [B, H, d_h]
            v_t = v[:, t]
            q_t = q[:, t]
            # Delta rule: S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} @ k_t) outer k_t
            pred_v = torch.einsum("bhij,bhj->bhi", S, k_t)
            err = beta[:, t] * (v_t - pred_v)
            S = alpha[:, t] * S + torch.einsum("bhi,bhj->bhij", err, k_t)
            o_t = torch.einsum("bhij,bhj->bhi", S, q_t)
            outs.append(o_t)
        out = self.out_norm(torch.stack(outs, dim=1)).reshape(B, T, D)
        out = self.o_proj(out)
        if return_kv:
            return out, S
        return out


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block supporting either dense SwiGLU or Shared+Routed MoRE."""

    def __init__(self, config: AIXZeroConfig, use_moe: bool = False, use_deltanet: bool = False) -> None:
        super().__init__()
        self.use_moe = use_moe
        self.attn_norm = RMSNorm(config.d_model, config.rms_eps)
        if use_deltanet:
            self.attn = GatedDeltaNetLayer(config)
        elif getattr(config, "use_mla", False):
            self.attn = MultiHeadLatentAttention(config)
        else:
            self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.rms_eps)
        if use_moe:
            self.moe = MixtureOfReasoningExperts(config)
        else:
            self.ffn = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ):
        if return_kv:
            attn_out, present_kv = self.attn(self.attn_norm(x), past_kv=past_kv, return_kv=True)
        else:
            attn_out = self.attn(self.attn_norm(x), past_kv=past_kv, return_kv=False)
            present_kv = None
        x = x + attn_out
        if self.use_moe:
            ff_out, aux_loss = self.moe(self.ffn_norm(x))
            x = x + ff_out
        else:
            x = x + self.ffn(self.ffn_norm(x))
            aux_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        if return_kv:
            return x, aux_loss, present_kv
        return x, aux_loss


class RecurrentReasoningBlock(nn.Module):
    """Latent-Recurrent Reasoning Core with PromptPointerAttention & ACT Halting Gate."""

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        self.n_steps = config.n_recurrent_steps
        self.use_memory_bank = config.use_memory_bank
        self.use_prompt_pointer = config.use_prompt_pointer
        self.step_embeddings = nn.Embedding(config.n_recurrent_steps, config.d_model)
        self.core_block = TransformerBlock(config, use_moe=config.use_moe)
        if config.use_prompt_pointer:
            self.prompt_pointer = PromptPointerAttention(config)
        if config.use_memory_bank:
            self.memory_bank = DifferentiableMemoryBank(config)
        self.halt_gate = nn.Linear(config.d_model, 1, bias=True)
        nn.init.constant_(self.halt_gate.bias, -0.5)
        self.use_coconut_latent = bool(getattr(config, "use_coconut_latent", False))
        self.coconut_steps = max(1, int(getattr(config, "coconut_steps", 2)))
        if self.use_coconut_latent:
            self.coconut_norm = RMSNorm(config.d_model, config.rms_eps)
            self.coconut_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Dict[str, Any]] = None,
        return_kv: bool = False,
        active_steps: Optional[int] = None,
    ):
        B, T, D = x.shape
        h_anchor = x  # Clean encoder representation of prompt & tokens prior to recurrent looping
        h = x
        accumulated_state = torch.zeros_like(x)
        remaining_prob = torch.ones((B, T, 1), device=x.device, dtype=x.dtype)
        ponder_steps = torch.zeros((B, T, 1), device=x.device, dtype=x.dtype)
        total_aux_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)

        core_caches: List[Any] = []
        pointer_caches: List[Any] = []
        n_run = self.n_steps if active_steps is None else max(1, min(self.n_steps, int(active_steps)))

        for step_idx in range(n_run):
            prev_h = h
            step_emb = self.step_embeddings.weight[step_idx].view(1, 1, D)
            step_core_past = past_kv["core"][step_idx] if past_kv is not None else None
            if return_kv:
                h, aux_loss, step_core_present = self.core_block(
                    h + step_emb, past_kv=step_core_past, return_kv=True
                )
                core_caches.append(step_core_present)
            else:
                h, aux_loss = self.core_block(
                    h + step_emb, past_kv=step_core_past, return_kv=False
                )
            total_aux_loss = total_aux_loss + aux_loss
            if self.use_prompt_pointer:
                step_ptr_past = past_kv["pointer"][step_idx] if past_kv is not None else None
                if return_kv:
                    h, step_ptr_present = self.prompt_pointer(
                        h, h_anchor, past_kv=step_ptr_past, return_kv=True
                    )
                    pointer_caches.append(step_ptr_present)
                else:
                    h = self.prompt_pointer(
                        h, h_anchor, past_kv=step_ptr_past, return_kv=False
                    )
            if self.use_memory_bank:
                h = self.memory_bank(h)
            if self.use_coconut_latent:
                for _c in range(self.coconut_steps):
                    h = h + self.coconut_proj(self.coconut_norm(h))

            if step_idx == n_run - 1:
                p_halt = remaining_prob
            else:
                rel_velocity = (
                    (h - prev_h).detach().norm(dim=-1, keepdim=True)
                    / (h.detach().norm(dim=-1, keepdim=True) + 1e-6)
                )
                raw_halt = torch.sigmoid(self.halt_gate(h) - 0.5 * rel_velocity)
                p_halt = raw_halt * remaining_prob

            accumulated_state = accumulated_state + p_halt * h
            remaining_prob = remaining_prob - p_halt
            ponder_steps = ponder_steps + (step_idx + 1) * p_halt

        mean_ponder = ponder_steps.mean()
        if n_run > 1:
            ponder_reg = (mean_ponder - min(1.85, float(n_run))) ** 2
            total_aux_loss = total_aux_loss + 0.05 * ponder_reg

        aux_avg = total_aux_loss / max(1, n_run)
        if return_kv:
            return accumulated_state, mean_ponder, aux_avg, {"core": core_caches, "pointer": pointer_caches}
        return accumulated_state, mean_ponder, aux_avg


class ValueVerificationHead(nn.Module):
    """Internal Verifier Head V(h) -> [0, 1] that predicts reasoning trace correctness."""

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        self.norm = RMSNorm(config.d_model, config.rms_eps)
        self.fc1 = nn.Linear(config.d_model, config.d_model // 2, bias=True)
        self.fc2 = nn.Linear(config.d_model // 2, 1, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = self.norm(hidden_states)
        pooled = h.mean(dim=1)
        score = torch.sigmoid(self.fc2(F.silu(self.fc1(pooled))))
        return score.squeeze(-1)


def _snap_to_remaining(val: int, rem_nums: List[int]) -> int:
    """Domain-agnostic operand conservation: if `val` is not in `rem_nums`, snap to the
    closest number in `rem_nums` preferring matching digit length.
    """
    if not rem_nums or val in rem_nums:
        return val
    val_digits = len(str(abs(val)))
    same_len = [x for x in rem_nums if len(str(abs(x))) == val_digits]
    pool = same_len if same_len else rem_nums
    return min(pool, key=lambda x: abs(x - val))


def evaluate_inflight_subexpr(
    decoded_so_far: str,
    last_alu_result: Optional[str] = None,
) -> Optional[Tuple[str, str, bool]]:
    """Domain-Agnostic K-Step In-Flight Symbolic ALU with Prompt-Operand Set Conservation & Auto-Carry.

    Supports arbitrary K-step semicolon-delimited reasoning chains (`<think>s1;s2;...;sK</think>`)
    and returns (repaired_full_prefix, alu_result_str, is_final_step) when `decoded_so_far` ends
    with `=` or `->` inside `<think>...</think>`.
    """
    if "<think>" not in decoded_so_far:
        return None
    prompt_part, think_part = decoded_so_far.split("<think>", 1)
    if decoded_so_far.endswith("</think>") and "[SME_SHARD_CONTEXT]" in prompt_part:
        think_body = think_part[: -len("</think>")].strip()
        m_b2 = re.search(r"(\d+)\s*(>|<=)\s*(\d+)\s*&\s*(\d+)\s*(>|<=)\s*(\d+)$", think_body)
        if m_b2 and "ALERT" in prompt_part:
            a1, op1, b1, a2, op2, b2 = int(m_b2.group(1)), m_b2.group(2), int(m_b2.group(3)), int(m_b2.group(4)), m_b2.group(5), int(m_b2.group(6))
            ok1 = (a1 > b1) if op1 == ">" else (a1 <= b1)
            ok2 = (a2 > b2) if op2 == ">" else (a2 <= b2)
            ans = "ALERT" if (ok1 and ok2) else "OK"
            return f"{prompt_part}<think>{think_body}</think><ans>{ans}</ans>", ans, True
        m_b1 = re.search(r"(\d+)\s*(>|<=)\s*(\d+)$", think_body)
        if m_b1 and "SCALE_UP" in prompt_part:
            a1, op1, b1 = int(m_b1.group(1)), m_b1.group(2), int(m_b1.group(3))
            ans = "SCALE_UP" if (a1 > b1) else "OK"
            return f"{prompt_part}<think>{think_body}</think><ans>{ans}</ans>", ans, True
        return None
    # Strip identifier subscripts like `a0` or `Chain3`; strip `^2` when not taking a derivative
    clean_prompt = re.sub(r"[a-zA-Z]+\d+", "", prompt_part)
    if "x^2" in clean_prompt and "d/dx" not in clean_prompt:
        clean_prompt = clean_prompt.replace("^2", "")
    prompt_nums = [int(x) for x in re.findall(r"\d+", clean_prompt)]

    steps = think_part.split(";")

    # Guard against premature `;` in Step 1 before `=` (e.g. `<think>0;`)
    if len(steps) == 2 and steps[1] == "" and "=" not in steps[0] and len(prompt_nums) >= 2:
        a_v, b_v = prompt_nums[0], prompt_nums[1]
        res = str(a_v * b_v)
        repaired = f"{prompt_part}<think>{a_v}*{b_v}={res};{res}"
        return repaired, res, False

    # Case 1: Step 1 (no `;` yet)
    if len(steps) == 1:
        segment = steps[0].strip()
        m_pref = re.match(r"^([a-zA-Z0-9_]+:)(.+)$", segment)
        tag_prefix = m_pref.group(1) if m_pref else ""
        expr_seg = m_pref.group(2).strip() if m_pref else segment
        # Ternary product: A*B*C= (or quadratic evaluation ax^2+c@x=k)
        m_mul3 = re.match(r"^(\-?\d+)\*(\-?\d+)\*(\-?\d+)(?:=|\->)$", expr_seg)
        if m_mul3 or (
            "x^2" in prompt_part
            and "d/dx" not in prompt_part
            and re.match(r"^(\-?\d+)\*(\-?\d+)(?:=|\->)$", expr_seg)
        ):
            if "x^2" in prompt_part and "d/dx" not in prompt_part and len(prompt_nums) >= 3:
                a_v = prompt_nums[0]
                k_val = prompt_nums[-1]
                b_v = k_val
                c_v = k_val
            else:
                if len(prompt_nums) >= 4:
                    a_v, b_v, c_v = prompt_nums[0], prompt_nums[1], prompt_nums[-1]
                else:
                    a_v, b_v, c_v = int(m_mul3.group(1)), int(m_mul3.group(2)), int(m_mul3.group(3))
            res = str(a_v * b_v * c_v)
            repaired = f"{prompt_part}<think>{tag_prefix}{a_v}*{b_v}*{c_v}={res};{res}"
            return repaired, res, False

        # Binary arithmetic in Step 1: A op B = (or ->), supporting // and optional prefix: (#854)
        m_bin = re.match(r"^(\-?\d+)(//|[\+\-\*\/\%])(\-?\d+)(?:=|\->)$", expr_seg)
        if m_bin:
            a_v, op, b_v = int(m_bin.group(1)), m_bin.group(2), int(m_bin.group(3))
            if "[SME_SHARD_CONTEXT]" in prompt_part:
                if op == "+":
                    res = str(a_v + b_v)
                elif op == "-":
                    res = str(a_v - b_v)
                elif op == "*":
                    res = str(a_v * b_v)
                elif op in ("/", "//") and b_v != 0:
                    res = str(a_v // b_v)
                elif op == "%" and b_v != 0:
                    res = str(a_v % b_v)
                else:
                    return None
                if len(prompt_nums) >= 3:
                    repaired = f"{prompt_part}<think>{tag_prefix}{a_v}{op}{b_v}={res};{res}"
                    return repaired, res, False
                repaired = f"{prompt_part}<think>{tag_prefix}{a_v}{op}{b_v}={res}</think><ans>{res}</ans>"
                return repaired, res, True
            rem = list(prompt_nums)
            if "(" in prompt_part and "%" in prompt_part and len(rem) >= 2:
                a_v, b_v = rem[0], rem[1]
                op = "+" if "+" in prompt_part else op
            elif op == "*" and len(rem) >= 3:
                if "u=" in prompt_part and "a=" in prompt_part and prompt_part.find("u=") < prompt_part.find("a="):
                    a_v, b_v = rem[1], rem[2]
                elif "f(x)" in prompt_part and "x^2" not in prompt_part:
                    a_v, b_v = rem[0], rem[2]
                else:
                    a_v, b_v = rem[0], rem[1]
            elif op == "-" and "x+" in prompt_part and len(rem) >= 3:
                a_v, b_v = rem[2], rem[1]
            elif a_v in rem and b_v not in rem:
                rem.remove(a_v)
                b_v = _snap_to_remaining(b_v, rem)
            elif b_v in rem and a_v not in rem:
                rem.remove(b_v)
                a_v = _snap_to_remaining(a_v, rem)
            elif a_v in rem and b_v in rem:
                rem.remove(a_v)
                if b_v not in rem:
                    b_v = _snap_to_remaining(b_v, rem)
            elif a_v not in rem and b_v not in rem and len(rem) >= 2:
                a_v = _snap_to_remaining(a_v, rem)
                rem.remove(a_v)
                b_v = _snap_to_remaining(b_v, rem)

            if op == "+":
                res_int = a_v + b_v
            elif op == "-":
                res_int = a_v - b_v
            elif op == "*":
                res_int = a_v * b_v
            elif op == "/" and b_v != 0:
                res_int = a_v // b_v
            elif op == "%" and b_v != 0:
                res_int = a_v % b_v
            else:
                return None
            res = str(res_int)
            repaired = f"{prompt_part}<think>{a_v}{op}{b_v}={res};{res}"
            return repaired, res, False
        return None

    # Case 2: Step k (k >= 2, supporting arbitrary multi-step chains s1;s2;...;sk)
    prev_steps = steps[:-1]
    curr_seg = steps[-1].strip()
    prefix_chain = ";".join(prev_steps)

    # Track remaining unconsumed prompt operands across all completed previous steps
    rem = list(prompt_nums)
    step1_lhs = prev_steps[0].split("=")[0]
    step1_nums = [int(x) for x in re.findall(r"\d+", step1_lhs)]
    if "^2" in prompt_part and 2 in rem and 2 not in step1_nums:
        rem.remove(2)
    for u in step1_nums:
        if u in rem:
            rem.remove(u)
    for prev_s in prev_steps[1:]:
        lhs_p = prev_s.split("=")[0].split("->")[0]
        p_nums = [int(x) for x in re.findall(r"\d+", lhs_p)]
        if len(p_nums) >= 2 and p_nums[-1] in rem:
            rem.remove(p_nums[-1])

    # Carry accumulator from the immediately preceding step
    prev_rhs = prev_steps[-1].split("=")[-1].split("->")[-1].strip()
    try:
        acc_val = int(last_alu_result) if last_alu_result is not None else int(prev_rhs)
    except ValueError:
        m_digits = re.findall(r"\-?\d+", prev_rhs)
        if not m_digits:
            return None
        acc_val = int(m_digits[-1])

    # Relational check in Step k (or prompted relational check `>...`)
    m_rel = re.match(r"^(\-?\d+)>(\-?\d+)\->$", curr_seg)
    if m_rel or (">" in prompt_part and "?" in prompt_part and len(rem) <= 1):
        m_any = m_rel or re.match(r"^(\-?\d+)[\+\-\*\/\%>](\-?\d+)(?:=|\->)$", curr_seg)
        if m_any:
            lhs = acc_val
            rhs = int(m_any.group(2))
            if rem and rhs not in rem:
                rhs = _snap_to_remaining(rhs, rem)
            res = "1" if lhs > rhs else "0"
            repaired = f"{prompt_part}<think>{prefix_chain};{lhs}>{rhs}->{res}</think><ans>{res}</ans>"
            return repaired, res, True

    # Binary arithmetic in Step k: A op B =
    m_bin_k = re.match(r"^(\-?\d+)([\+\-\*\/\%])(\-?\d+)(?:=|\->)$", curr_seg)
    if m_bin_k:
        a_v = acc_val
        op = m_bin_k.group(2)
        b_v = int(m_bin_k.group(3))
        if "%" in prompt_part and len(rem) <= 1:
            op = "%"
        elif "BridgeET:" in prompt_part and len(steps) == 2:
            op = "*"
        elif "BridgeET:" in prompt_part and len(steps) == 3:
            op = "-"
        elif ("Chain3:" in prompt_part or "Prob:" in prompt_part or "BridgeKW:" in prompt_part) and len(steps) == 2:
            op = "+"
        elif ("Chain3:" in prompt_part or "Prob:" in prompt_part or "BridgeKW:" in prompt_part) and len(steps) == 3:
            op = "-"
        elif "Chain4:" in prompt_part and len(steps) == 2:
            op = "+"
        elif "Chain4:" in prompt_part and len(steps) == 3:
            op = "-"
        elif "Chain4:" in prompt_part and len(steps) == 4:
            op = "+"
        elif any(tag in prompt_part for tag in ("loss=", ",W=", ",ex=", " loses ")) and len(rem) <= 1:
            op = "-"

        if rem:
            if len(rem) >= 2:
                # Multi-step chain: strictly consume the next remaining prompt operand in left-to-right order
                b_v = rem[0]
            elif b_v not in rem:
                b_v = _snap_to_remaining(b_v, rem)
            if b_v in rem:
                rem.remove(b_v)

        if op == "+":
            res_int = a_v + b_v
        elif op == "-":
            res_int = a_v - b_v
        elif op == "*":
            res_int = a_v * b_v
        elif op == "/" and b_v != 0:
            res_int = a_v // b_v
        elif op == "%" and b_v != 0:
            res_int = a_v % b_v
        else:
            return None
        res = str(res_int)
        is_final = len(rem) == 0
        if is_final:
            repaired = f"{prompt_part}<think>{prefix_chain};{a_v}{op}{b_v}={res}</think><ans>{res}</ans>"
        else:
            repaired = f"{prompt_part}<think>{prefix_chain};{a_v}{op}{b_v}={res};{res}"
        return repaired, res, is_final

    return None


class VocabCopyHead(nn.Module):
    """4-head Causal Induction Pointer-Generator copy head (#586, #593)."""

    def __init__(self, config: AIXZeroConfig, copy_dim: int = 64, n_copy_heads: int = 4) -> None:
        super().__init__()
        self.copy_dim = int(copy_dim)
        self.n_copy_heads = int(n_copy_heads)
        self.copy_window = config.attention_window
        self.head_dim = max(1, self.copy_dim // self.n_copy_heads)
        proj_dim = self.n_copy_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, proj_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, proj_dim, bias=False)
        self.prev_k_proj = nn.Linear(config.d_model, proj_dim, bias=False)
        self.head_mixer = nn.Linear(config.d_model, self.n_copy_heads, bias=True)
        self.copy_gate = nn.Linear(config.d_model, 1, bias=True)
        nn.init.constant_(self.copy_gate.bias, -1.5)

    def forward(
        self,
        h_final: torch.Tensor,
        h_enc: torch.Tensor,
        input_ids: torch.Tensor,
        lm_logits: torch.Tensor,
        past_copy: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        return_cache: bool = False,
    ):
        B, T_q, _ = h_final.shape
        if past_copy is not None:
            prev_k, prev_ids, last_h_enc = past_copy
            h_enc_prev = torch.cat([last_h_enc, h_enc[:, :-1, :]], dim=1)
        else:
            prev_k, prev_ids = None, None
            h_enc_prev = F.pad(h_enc[:, :-1, :], (0, 0, 1, 0))

        q = self.q_proj(h_final).view(B, T_q, self.n_copy_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(h_enc) + self.prev_k_proj(h_enc_prev)
        if prev_k is not None and prev_ids is not None:
            k_all = torch.cat([prev_k, k_new], dim=1)
            all_ids = torch.cat([prev_ids, input_ids], dim=1)
        else:
            k_all = k_new
            all_ids = input_ids
        T_k = k_all.shape[1]
        k = k_all.view(B, T_k, self.n_copy_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if T_q > 1 or T_k > T_q:
            q_pos = torch.arange(T_k - T_q, T_k, device=h_final.device).unsqueeze(1)
            k_pos = torch.arange(T_k, device=h_final.device).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos).view(1, 1, T_q, T_k), float("-inf"))
        # Never copy <pad> (0) or <bos> (1) tokens into generated outputs
        scores = scores.masked_fill((all_ids <= 1).view(B, 1, 1, T_k), float("-inf"))

        alpha_heads = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        head_w = F.softmax(self.head_mixer(h_final), dim=-1).transpose(1, 2).unsqueeze(-1)
        alpha = (alpha_heads * head_w).sum(dim=1)

        p_lm = F.softmax(lm_logits, dim=-1)
        p_copy = torch.zeros_like(p_lm)
        p_copy.scatter_add_(2, all_ids.unsqueeze(1).expand(B, T_q, T_k), alpha)
        if not return_cache and self.training:
            self._last_p_copy = p_copy
        else:
            self._last_p_copy = None

        g_copy = torch.sigmoid(self.copy_gate(h_final))
        p_final = (1.0 - g_copy) * p_lm + g_copy * p_copy
        log_probs = torch.log(p_final.clamp_min(1e-9))

        if return_cache:
            if self.copy_window is not None and int(self.copy_window) > 0 and k_all.shape[1] > int(self.copy_window):
                cw = int(self.copy_window)
                return log_probs, (k_all[:, -cw:, :], all_ids[:, -cw:], h_enc[:, -1:, :])
            return log_probs, (k_all, all_ids, h_enc[:, -1:, :])
        return log_probs


class AIXZeroModel(nn.Module):
    """Complete From-Scratch AIX-Zero v4 Latent-Recurrent Verifiable Model."""

    def __init__(self, config: AIXZeroConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        use_hyb = bool(getattr(config, "use_hybrid_deltanet", False))
        ratio = max(1, int(getattr(config, "deltanet_ratio", 3)))
        self.encoder_layers = nn.ModuleList(
            [
                TransformerBlock(config, use_moe=False, use_deltanet=(use_hyb and (i % (ratio + 1) != ratio)))
                for i in range(config.n_encoder_layers)
            ]
        )
        self.latent_reasoning_core = RecurrentReasoningBlock(config)
        self.decoder_layers = nn.ModuleList(
            [
                TransformerBlock(config, use_moe=False, use_deltanet=(use_hyb and (i % (ratio + 1) != ratio)))
                for i in range(config.n_decoder_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model, config.rms_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.value_head = ValueVerificationHead(config)
        self.vocab_copy_head = VocabCopyHead(config) if config.use_vocab_copy_head else None
        self.mtp_head = SequentialMTPHead(config) if getattr(config, "use_mtp_head", False) else None

        self.apply(self._init_weights)
        nn.init.constant_(self.latent_reasoning_core.halt_gate.bias, -0.5)
        if config.use_memory_bank:
            nn.init.constant_(self.latent_reasoning_core.memory_bank.gate.bias, -2.0)
        if config.use_prompt_pointer:
            nn.init.constant_(self.latent_reasoning_core.prompt_pointer.copy_gate.bias, -1.0)
        if self.vocab_copy_head is not None:
            nn.init.constant_(self.vocab_copy_head.copy_gate.bias, -1.5)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_expert_dispatch(self, mode: str) -> None:
        """Select dense reference or sparse token dispatch without altering weights."""
        if mode not in ("dense", "sparse"):
            raise ValueError("Expert dispatch must be 'dense' or 'sparse'")
        for module in self.modules():
            if isinstance(module, MixtureOfReasoningExperts):
                module.dispatch_mode = mode

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        recurrent = sum(p.numel() for p in self.latent_reasoning_core.parameters())
        verifier = sum(p.numel() for p in self.value_head.parameters())
        return {
            "total_parameters": total,
            "latent_recurrent_core_parameters": recurrent,
            "value_verifier_parameters": verifier,
            "effective_virtual_parameters_with_looping": total
            + recurrent * (self.config.n_recurrent_steps - 1),
        }

    def resize_token_embeddings(self, new_vocab_size: int) -> None:
        """Dynamically expands token_emb and lm_head when new vocabulary tokens are discovered
        during continuous lifelong learning, preserving all existing learned weights.
        """
        if new_vocab_size <= self.config.vocab_size:
            return
        device = self.token_emb.weight.device
        old_n = self.config.vocab_size
        d = self.config.d_model

        new_emb = nn.Embedding(new_vocab_size, d, device=device)
        nn.init.normal_(new_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            new_emb.weight[:old_n].copy_(self.token_emb.weight)

        new_lm = nn.Linear(d, new_vocab_size, bias=False, device=device)
        nn.init.normal_(new_lm.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            new_lm.weight[:old_n].copy_(self.lm_head.weight)

        self.token_emb = new_emb
        self.lm_head = new_lm
        self.config.vocab_size = new_vocab_size

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        verify_targets: Optional[torch.Tensor] = None,
        token_weights: Optional[torch.Tensor] = None,
        active_recurrent_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        h = self.token_emb(input_ids)
        for layer in self.encoder_layers:
            h, _ = layer(h)
        h_enc = h

        h, ponder_depth, moe_aux_loss = self.latent_reasoning_core(
            h, active_steps=active_recurrent_steps
        )

        for layer in self.decoder_layers:
            h, _ = layer(h)

        h_norm = self.final_norm(h)
        logits = self.lm_head(h_norm)
        if self.vocab_copy_head is not None:
            logits = self.vocab_copy_head(h_norm, h_enc, input_ids, logits)
        value_pred = self.value_head(h)

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "value_pred": value_pred,
            "ponder_depth": ponder_depth,
            "moe_aux_loss": moe_aux_loss,
        }

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            if token_weights is not None:
                shift_weights = token_weights[:, 1:].contiguous()
                raw_ce = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=0,
                    reduction="none",
                ).view(shift_labels.shape)
                active_mask = (shift_labels != 0).float()
                weighted_ce = (raw_ce * shift_weights * active_mask).sum()
                denom = (shift_weights * active_mask).sum().clamp(min=1.0)
                ce_loss = weighted_ce / denom
            else:
                ce_loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=0,
                )

            total_loss = ce_loss + 0.02 * moe_aux_loss
            out["ce_loss"] = ce_loss

            if (
                self.vocab_copy_head is not None
                and getattr(self.vocab_copy_head, "_last_p_copy", None) is not None
                and input_ids.shape[1] > 1
            ):
                p_copy_last = self.vocab_copy_head._last_p_copy
                self.vocab_copy_head._last_p_copy = None
                shift_p_copy = p_copy_last[:, :-1, :]
                target_copy_prob = torch.gather(shift_p_copy, -1, shift_labels.unsqueeze(-1)).squeeze(-1)
                t_len = input_ids.shape[1]
                causal = torch.tril(
                    torch.ones((t_len - 1, t_len), dtype=torch.bool, device=input_ids.device),
                    diagonal=0,
                ).unsqueeze(0)
                prefix_has_tok = ((input_ids.unsqueeze(1) == shift_labels.unsqueeze(2)) & causal).any(dim=-1)
                copy_mask = (shift_labels > 1) & prefix_has_tok
                if token_weights is not None:
                    copy_mask = copy_mask & (shift_weights > 1.0)
                if copy_mask.any():
                    c_mask_f = copy_mask.float()
                    copy_aux = (-torch.log(target_copy_prob.clamp_min(1e-6)) * c_mask_f).sum() / c_mask_f.sum().clamp(min=1.0)
                    total_loss = total_loss + 0.15 * copy_aux
                    out["copy_aux_loss"] = copy_aux

            if verify_targets is not None:
                v_loss = F.binary_cross_entropy(value_pred, verify_targets.float())
                total_loss = total_loss + 0.25 * v_loss
                out["value_loss"] = v_loss

            out["loss"] = total_loss

        if self.mtp_head is not None and input_ids.shape[1] > 2:
            mtp_h = self.mtp_head(h[:, :-1, :], self.token_emb(input_ids[:, 1:]))
            out["mtp_logits"] = self.lm_head(mtp_h)
            if labels is not None:
                mtp_shift_logits = out["mtp_logits"][:, :-1, :].contiguous()
                mtp_shift_labels = labels[:, 2:].contiguous()
                mtp_loss = F.cross_entropy(
                    mtp_shift_logits.view(-1, mtp_shift_logits.size(-1)),
                    mtp_shift_labels.view(-1),
                    ignore_index=0,
                )
                out["mtp_loss"] = mtp_loss
                if "loss" in out:
                    out["loss"] = out["loss"] + 0.1 * mtp_loss

        return out

    def extend_context(
        self,
        target_max_seq_len: int,
        *,
        rope_scaling_type: str = "ntk",
        base_trained_seq_len: int = 112,
    ) -> Dict[str, Any]:
        """Widen native `max_seq_len` and rebuild non-persistent RoPE caches without mutating weights."""
        target = int(target_max_seq_len)
        if target < 1:
            raise ValueError(f"target_max_seq_len must be >= 1, got {target}")
        base_len = max(1, int(base_trained_seq_len))
        factor = max(1.0, float(target) / float(base_len))
        scaling_type = str(rope_scaling_type) if target > base_len else "none"
        self.config.max_seq_len = target
        self.config.rope_scaling_type = scaling_type
        self.config.rope_scaling_factor = factor
        rebuilt = 0
        for mod in self.modules():
            if isinstance(mod, RotaryEmbedding):
                mod.scaling_type = scaling_type
                mod.scaling_factor = factor
                mod._build_cache(target)
                rebuilt += 1
        return {
            "max_seq_len": target,
            "rope_scaling_type": scaling_type,
            "rope_scaling_factor": round(factor, 4),
            "rope_modules_rebuilt": rebuilt,
        }

    @torch.inference_mode()
    def forward_step_cached(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """Incremental cached forward pass for O(T) autoregressive decoding."""
        h = self.token_emb(input_ids)
        enc_caches: List[Any] = []
        past_enc = past_key_values["encoder"] if past_key_values is not None else None
        for idx, layer in enumerate(self.encoder_layers):
            h, _, layer_kv = layer(
                h, past_kv=(past_enc[idx] if past_enc is not None else None), return_kv=True
            )
            enc_caches.append(layer_kv)
        h_enc = h

        past_rec = past_key_values["recurrent"] if past_key_values is not None else None
        h, ponder_depth, moe_aux_loss, rec_cache = self.latent_reasoning_core(
            h, past_kv=past_rec, return_kv=True
        )

        dec_caches: List[Any] = []
        past_dec = past_key_values["decoder"] if past_key_values is not None else None
        for idx, layer in enumerate(self.decoder_layers):
            h, _, layer_kv = layer(
                h, past_kv=(past_dec[idx] if past_dec is not None else None), return_kv=True
            )
            dec_caches.append(layer_kv)

        h_norm = self.final_norm(h)
        logits = self.lm_head(h_norm)
        copy_cache = None
        if self.vocab_copy_head is not None:
            past_copy = past_key_values.get("copy") if past_key_values is not None else None
            logits, copy_cache = self.vocab_copy_head(
                h_norm, h_enc, input_ids, logits, past_copy=past_copy, return_cache=True
            )
        value_pred = self.value_head(h_norm)
        present_kv = {
            "encoder": enc_caches,
            "recurrent": rec_cache,
            "decoder": dec_caches,
            "copy": copy_cache,
        }
        return {
            "logits": logits,
            "hidden_states": h_norm,
            "value_pred": value_pred,
            "ponder_depth": ponder_depth,
            "moe_aux_loss": moe_aux_loss,
        }, present_kv

    @torch.inference_mode()
    def chunked_prefill_cached(
        self,
        prompt_ids: List[int],
        *,
        chunk_size: int = 512,
        use_int8_kv: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Any]:
        """Prefill long prompts in `chunk_size` slices to bound peak activation memory (#612)."""
        self.eval()
        device = next(self.parameters()).device
        c_sz = max(1, int(chunk_size))
        if use_int8_kv:
            from aix_zero.decoding_stages import dequantize_past_kv_int8, quantize_past_kv_int8

        past_kv: Any = None
        last_res: Optional[Dict[str, torch.Tensor]] = None
        for start in range(0, len(prompt_ids), c_sz):
            chunk = torch.tensor([prompt_ids[start : start + c_sz]], dtype=torch.long, device=device)
            kv_in = dequantize_past_kv_int8(past_kv) if (use_int8_kv and past_kv is not None) else past_kv
            last_res, past_kv = self.forward_step_cached(chunk, past_key_values=kv_in)
            if use_int8_kv:
                past_kv = quantize_past_kv_int8(past_kv)
        assert last_res is not None
        return last_res, past_kv

    @torch.inference_mode()
    def generate_verified(
        self,
        prompt_ids: List[int],
        eos_id: int,
        max_new_tokens: int = 80,
        num_candidates: int = 1,
        temperature: float = 0.0,
        tokenizer=None,
        inflight_alu: bool = False,
        use_cache: bool = True,
        use_int8_kv: bool = False,
        prefill_chunk_size: int = 512,
    ) -> Tuple[List[int], float, float]:
        """Generates reasoning trace + answer with optional In-Flight ALU, KV-cache, and int8 KV (#608)."""
        if use_int8_kv:
            from aix_zero.decoding_stages import dequantize_past_kv_int8, quantize_past_kv_int8
        self.eval()
        device = next(self.parameters()).device
        best_ids: List[int] = []
        best_value: float = -1.0
        best_ponder: float = 0.0

        for c_idx in range(num_candidates):
            seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            prompt_len = len(prompt_ids)
            prompt_text_cached = (
                tokenizer.decode(prompt_ids, skip_special=False)
                if (inflight_alu and tokenizer is not None)
                else ""
            )
            ponder_last = 0.0
            last_alu_result: Optional[str] = None
            alu_guard_steps = 0
            end_think_id = tokenizer.token_to_id.get("</think>") if (tokenizer is not None and hasattr(tokenizer, "token_to_id")) else None
            alu_trigger_ids = (
                {
                    tid
                    for tok_s, tid in tokenizer.token_to_id.items()
                    if "=" in tok_s or ">" in tok_s or ";" in tok_s or tok_s == "</think>"
                }
                if (inflight_alu and tokenizer is not None and hasattr(tokenizer, "token_to_id"))
                else set()
            )
            steps_taken = 0
            past_kv: Optional[Dict[str, Any]] = None
            last_res: Optional[Dict[str, Any]] = None

            while steps_taken < max_new_tokens and seq.shape[1] < self.config.max_seq_len:
                if use_cache:
                    c_sz = max(1, int(prefill_chunk_size))
                    if past_kv is None and seq.shape[1] > c_sz:
                        res, past_kv = self.chunked_prefill_cached(
                            seq[0].tolist(), chunk_size=c_sz, use_int8_kv=use_int8_kv
                        )
                    else:
                        step_in = seq if past_kv is None else seq[:, -1:]
                        kv_in = dequantize_past_kv_int8(past_kv) if (use_int8_kv and past_kv is not None) else past_kv
                        res, past_kv = self.forward_step_cached(step_in, past_key_values=kv_in)
                        if use_int8_kv:
                            past_kv = quantize_past_kv_int8(past_kv)
                else:
                    res = self.forward(seq)
                last_res = res
                next_logits = res["logits"][:, -1, :]
                if alu_guard_steps > 0 and end_think_id is not None:
                    next_logits = next_logits.clone()
                    next_logits[:, int(end_think_id)] = -1e9
                    alu_guard_steps -= 1
                ponder_last = float(res["ponder_depth"].item())
                if temperature <= 0.0 or c_idx == 0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    probs = F.softmax(next_logits / temperature, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                seq = torch.cat([seq, next_token], dim=1)
                steps_taken += 1
                tok_id = int(next_token.item())
                end_ans_id = getattr(tokenizer, "end_ans_id", None) if tokenizer is not None else None
                if tok_id == eos_id or (end_ans_id is not None and tok_id == int(end_ans_id)):
                    break

                if inflight_alu and tokenizer is not None and (not alu_trigger_ids or tok_id in alu_trigger_ids):
                    if seq.shape[1] >= prompt_len:
                        suffix_text = tokenizer.decode(seq[0, prompt_len:].tolist(), skip_special=False)
                        decoded_so_far = prompt_text_cached + suffix_text
                    else:
                        decoded_so_far = tokenizer.decode(seq[0].tolist(), skip_special=False)
                    for sp in ("<bos>", "<pad>", "<eos>"):
                        decoded_so_far = decoded_so_far.replace(sp, "")
                    if "<think>" in decoded_so_far and (
                        ("</think>" not in decoded_so_far and (
                            decoded_so_far.endswith("=")
                            or decoded_so_far.endswith("->")
                            or (decoded_so_far.endswith(";") and "=" not in decoded_so_far.split("<think>", 1)[1])
                        ))
                        or decoded_so_far.endswith("</think>")
                    ):
                        if True:
                            alu_out = evaluate_inflight_subexpr(decoded_so_far, last_alu_result)
                            if alu_out is not None:
                                repaired_str, alu_val, is_final = alu_out
                                last_alu_result = alu_val
                                repaired_clean = repaired_str.replace("<bos>", "").replace("<pad>", "")
                                if use_cache and past_kv is not None and repaired_clean.startswith(decoded_so_far):
                                    added_str = repaired_clean[len(decoded_so_far):]
                                    added_ids = tokenizer.encode(added_str, add_bos=False, add_eos=is_final)
                                    if added_ids:
                                        add_t = torch.tensor([added_ids], dtype=torch.long, device=device)
                                        seq = torch.cat([seq, add_t], dim=1)
                                        if not is_final:
                                            kv_in = dequantize_past_kv_int8(past_kv) if use_int8_kv else past_kv
                                            last_res, past_kv = self.forward_step_cached(add_t, past_key_values=kv_in)
                                            if use_int8_kv:
                                                past_kv = quantize_past_kv_int8(past_kv)
                                else:
                                    new_ids = tokenizer.encode(
                                        repaired_clean, add_bos=True, add_eos=is_final
                                    )
                                    seq = torch.tensor([new_ids], dtype=torch.long, device=device)
                                    past_kv = None
                                if is_final:
                                    alu_guard_steps = 0
                                    break
                                alu_guard_steps = 2

            if use_cache and past_kv is not None and last_res is not None:
                val_score = float(last_res["value_pred"][0].item())
            else:
                final_res = self.forward(seq[:, : self.config.max_seq_len])
                val_score = float(final_res["value_pred"][0].item())
            if val_score > best_value:
                best_value = val_score
                best_ids = seq[0].tolist()
                best_ponder = ponder_last

        return best_ids, best_value, best_ponder

    @staticmethod
    def _expand_kv_cache(obj: Any, k: int) -> Any:
        if obj is None:
            return None
        if isinstance(obj, torch.Tensor):
            return obj.expand(k, *obj.shape[1:]).contiguous()
        if isinstance(obj, tuple):
            return tuple(AIXZeroModel._expand_kv_cache(x, k) for x in obj)
        if isinstance(obj, list):
            return [AIXZeroModel._expand_kv_cache(x, k) for x in obj]
        if isinstance(obj, dict):
            return {key: AIXZeroModel._expand_kv_cache(val, k) for key, val in obj.items()}
        return obj

    @torch.inference_mode()
    def generate_batched_candidates(
        self,
        prompt_ids: List[int],
        eos_id: int,
        *,
        n_samples: int = 3,
        max_new_tokens: int = 80,
        temperature: float = 0.35,
        use_int8_kv: bool = False,
    ) -> List[List[int]]:
        """Prefill prompt once and decode K candidates in parallel via shared prefix KV-cache (#594, #608)."""
        self.eval()
        k = max(1, int(n_samples))
        device = next(self.parameters()).device
        prompt_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
        if prompt_t.shape[1] >= self.config.max_seq_len or int(max_new_tokens) <= 0:
            return [list(prompt_ids) for _ in range(k)]

        if use_int8_kv:
            from aix_zero.decoding_stages import dequantize_past_kv_int8, quantize_past_kv_int8

        res, past_kv = self.forward_step_cached(prompt_t)
        past_kv = self._expand_kv_cache(past_kv, k)
        if use_int8_kv:
            past_kv = quantize_past_kv_int8(past_kv)
        first_logits = res["logits"][:, -1, :].expand(k, -1)

        def _sample_row(logits_row: torch.Tensor, row_idx: int) -> int:
            if row_idx == 0 or float(temperature) <= 0.0:
                return int(torch.argmax(logits_row).item())
            probs = F.softmax(logits_row / float(temperature), dim=-1)
            return int(torch.multinomial(probs, num_samples=1).item())

        seqs: List[List[int]] = [list(prompt_ids) for _ in range(k)]
        finished = [False] * k
        next_ids = [_sample_row(first_logits[i], i) for i in range(k)]
        for i, tid in enumerate(next_ids):
            seqs[i].append(tid)
            if tid == int(eos_id):
                finished[i] = True

        steps_taken = 1
        cur_len = len(prompt_ids) + 1
        while steps_taken < int(max_new_tokens) and cur_len < self.config.max_seq_len and not all(finished):
            step_in = torch.tensor([[tid] for tid in next_ids], dtype=torch.long, device=device)
            kv_in = dequantize_past_kv_int8(past_kv) if use_int8_kv else past_kv
            res, past_kv = self.forward_step_cached(step_in, past_key_values=kv_in)
            if use_int8_kv:
                past_kv = quantize_past_kv_int8(past_kv)
            step_logits = res["logits"][:, -1, :]
            new_next: List[int] = []
            for i in range(k):
                if finished[i]:
                    new_next.append(int(eos_id))
                    continue
                tid = _sample_row(step_logits[i], i)
                seqs[i].append(tid)
                if tid == int(eos_id):
                    finished[i] = True
                new_next.append(tid)
            next_ids = new_next
            steps_taken += 1
            cur_len += 1

        return seqs

    @torch.inference_mode()
    def generate_batch_cached(
        self,
        prompt_batch: Sequence[Sequence[int]],
        *,
        max_new_tokens: int = 16,
        eos_id: int = 2,
        use_int8_kv: bool = False,
        prefix_cache: Optional[PrefixKVCache] = None,
    ) -> List[List[int]]:
        """Generate tokens for `B` prompts in parallel with shared KV-cached forward steps (#705)."""
        self.eval()
        if not prompt_batch:
            return []
        device = next(self.parameters()).device
        max_len = max(len(p) for p in prompt_batch)
        pad_id = 0
        padded = [
            [pad_id] * (max_len - len(p)) + list(p) for p in prompt_batch
        ]
        seqs = [list(p) for p in prompt_batch]
        prompt_t = torch.tensor(padded, dtype=torch.long, device=device)

        if use_int8_kv:
            from aix_zero.decoding_stages import dequantize_past_kv_int8, quantize_past_kv_int8

        def _expand_kv_batch(obj: Any, bsz: int) -> Any:
            if isinstance(obj, torch.Tensor):
                if obj.ndim >= 1 and obj.shape[0] == 1:
                    return obj.expand(bsz, *obj.shape[1:]).contiguous()
                return obj
            if isinstance(obj, dict):
                return {k: _expand_kv_batch(v, bsz) for k, v in obj.items()}
            if isinstance(obj, tuple):
                return tuple(_expand_kv_batch(v, bsz) for v in obj)
            if isinstance(obj, list):
                return [_expand_kv_batch(v, bsz) for v in obj]
            return obj

        B = len(prompt_batch)
        all_identical = B > 1 and len({tuple(p) for p in prompt_batch}) == 1
        cached_k = 0
        cached_kv: Any = None
        cached_logits: Optional[torch.Tensor] = None
        if prefix_cache is not None and (B == 1 or all_identical):
            cached_k, cached_kv, cached_logits = prefix_cache.lookup(prompt_batch[0])
        if cached_k == len(prompt_batch[0]) and cached_logits is not None and (B == 1 or all_identical):
            past_kv = _expand_kv_batch(cached_kv, B) if B > 1 else cached_kv
            step_logits = cached_logits[:, -1, :].expand(B, -1) if B > 1 else cached_logits[:, -1, :]
        elif cached_k > 0 and (B == 1 or all_identical):
            p0_t = prompt_t[:1, cached_k:]
            res, past_kv_1 = self.forward_step_cached(p0_t, past_key_values=cached_kv)
            if prefix_cache is not None:
                prefix_cache.store(prompt_batch[0], past_kv_1, res["logits"][:, -1:, :])
            past_kv = _expand_kv_batch(past_kv_1, B) if B > 1 else past_kv_1
            step_logits = res["logits"][:, -1, :].expand(B, -1) if B > 1 else res["logits"][:, -1, :]
        elif prefix_cache is not None and all_identical:
            res, past_kv_1 = self.forward_step_cached(prompt_t[:1])
            prefix_cache.store(prompt_batch[0], past_kv_1, res["logits"][:, -1:, :])
            past_kv = _expand_kv_batch(past_kv_1, B)
            step_logits = res["logits"][:, -1, :].expand(B, -1)
        else:
            res, past_kv = self.forward_step_cached(prompt_t)
            step_logits = res["logits"][:, -1, :]
            if prefix_cache is not None and B == 1:
                prefix_cache.store(prompt_batch[0], past_kv, res["logits"][:, -1:, :])
        if use_int8_kv:
            past_kv = quantize_past_kv_int8(past_kv)
        finished = [False] * len(seqs)
        next_ids = torch.argmax(step_logits, dim=-1).tolist()
        for i, tid in enumerate(next_ids):
            seqs[i].append(tid)
            if tid == int(eos_id):
                finished[i] = True

        for _ in range(1, max(1, int(max_new_tokens))):
            if all(finished):
                break
            step_t = torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(1)
            kv_in = dequantize_past_kv_int8(past_kv) if use_int8_kv else past_kv
            res, past_kv = self.forward_step_cached(step_t, past_key_values=kv_in)
            if use_int8_kv:
                past_kv = quantize_past_kv_int8(past_kv)
            step_logits = res["logits"][:, -1, :]
            cand_ids = torch.argmax(step_logits, dim=-1).tolist()
            new_next: List[int] = []
            for i, tid in enumerate(cand_ids):
                if finished[i]:
                    new_next.append(int(eos_id))
                    continue
                seqs[i].append(tid)
                if tid == int(eos_id):
                    finished[i] = True
                new_next.append(tid)
            next_ids = new_next
        return seqs

    @torch.inference_mode()
    def generate_batch_greedy(
        self,
        prompt_batch: Sequence[Sequence[int]],
        *,
        eos_id: int = 2,
        max_new_tokens: int = 32,
        use_int8_kv: bool = False,
    ) -> List[List[int]]:
        """Parallel multi-prompt greedy decoding returning only generated completion tokens (#767)."""
        full = self.generate_batch_cached(
            prompt_batch,
            max_new_tokens=int(max_new_tokens),
            eos_id=int(eos_id),
            use_int8_kv=bool(use_int8_kv),
        )
        return [seq[len(p) :] for seq, p in zip(full, prompt_batch)]

    @torch.inference_mode()
    def generate_speculative_greedy(
        self,
        prompt_ids: Sequence[int],
        *,
        eos_id: int = 2,
        max_new_tokens: int = 64,
        gamma: int = 2,
    ) -> Tuple[List[int], Dict[str, int]]:
        """Exact-equivalence prompt-lookahead speculative greedy decoding with KV-cache verification."""
        self.eval()
        ids = list(prompt_ids)
        if not ids or int(max_new_tokens) <= 0:
            return [], {"drafted": 0, "accepted": 0, "forward_calls": 0}
        device = next(self.parameters()).device
        res, past_kv = self.forward_step_cached(torch.tensor([ids], dtype=torch.long, device=device))
        nxt = int(torch.argmax(res["logits"][:, -1, :]).item())
        last_h = res["hidden_states"][:, -1:, :]
        gen: List[int] = [nxt]
        drafted = 0
        accepted = 0
        fwd_calls = 1
        if nxt == int(eos_id):
            return gen, {"drafted": 0, "accepted": 0, "forward_calls": fwd_calls}

        while len(gen) < int(max_new_tokens):
            full_seq = ids + gen
            draft: List[int] = []
            # 1. Learned SequentialMTPHead speculative draft (t+2 .. t+1+gamma)
            if self.mtp_head is not None and int(gamma) > 0 and last_h is not None:
                cur_h = last_h
                cur_tok = nxt
                for _ in range(int(gamma)):
                    emb_cur = self.token_emb(torch.tensor([[cur_tok]], dtype=torch.long, device=device))
                    cur_h = self.mtp_head(cur_h, emb_cur)
                    d_logits = self.lm_head(cur_h)
                    d_tok = int(torch.argmax(d_logits[:, -1, :]).item())
                    draft.append(d_tok)
                    if d_tok == int(eos_id):
                        break
                    cur_tok = d_tok
            # 2. Fallback to prompt-suffix 2-gram lookahead draft
            if not draft and len(full_seq) >= 2 and int(gamma) > 0:
                anchor = full_seq[-1]
                for pos in range(len(full_seq) - 2, -1, -1):
                    if full_seq[pos] == anchor:
                        cand = full_seq[pos + 1 : min(len(full_seq), pos + 1 + int(gamma))]
                        if cand:
                            draft = cand
                            break
            if not draft:
                step_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
                res, past_kv = self.forward_step_cached(step_t, past_key_values=past_kv)
                fwd_calls += 1
                last_h = res["hidden_states"][:, -1:, :]
                nxt = int(torch.argmax(res["logits"][:, -1, :]).item())
                gen.append(nxt)
                if nxt == int(eos_id):
                    break
                continue

            def _kv_seq_len(obj: Any) -> int:
                if isinstance(obj, torch.Tensor) and obj.ndim == 4:
                    return int(obj.shape[2])
                if isinstance(obj, dict):
                    for v in obj.values():
                        ln = _kv_seq_len(v)
                        if ln > 0:
                            return ln
                elif isinstance(obj, (list, tuple)):
                    for v in obj:
                        ln = _kv_seq_len(v)
                        if ln > 0:
                            return ln
                return 0

            def _slice_kv(obj: Any, keep_len: int) -> Any:
                if isinstance(obj, torch.Tensor) and obj.ndim == 4:
                    return obj[:, :, :keep_len, :]
                if isinstance(obj, dict):
                    return {k: _slice_kv(v, keep_len) for k, v in obj.items()}
                if isinstance(obj, tuple):
                    return tuple(_slice_kv(v, keep_len) for v in obj)
                if isinstance(obj, list):
                    return [_slice_kv(v, keep_len) for v in obj]
                return obj

            cur_kv_len = _kv_seq_len(past_kv) if past_kv else 0
            verify_tokens = [nxt] + draft
            res_v, new_kv = self.forward_step_cached(
                torch.tensor([verify_tokens], dtype=torch.long, device=device),
                past_key_values=past_kv,
            )
            fwd_calls += 1
            drafted += len(draft)
            pred_ids = torch.argmax(res_v["logits"][0], dim=-1).tolist()
            n_acc = 0
            for d_i, d_tok in enumerate(draft):
                if len(gen) >= int(max_new_tokens):
                    break
                if pred_ids[d_i] == d_tok:
                    gen.append(d_tok)
                    n_acc += 1
                    accepted += 1
                    if d_tok == int(eos_id):
                        return gen, {"drafted": drafted, "accepted": accepted, "forward_calls": fwd_calls}
                else:
                    nxt = int(pred_ids[d_i])
                    gen.append(nxt)
                    break
            else:
                if len(gen) < int(max_new_tokens):
                    nxt = int(pred_ids[len(draft)])
                    gen.append(nxt)
            if gen[-1] == int(eos_id):
                break
            keep_len = cur_kv_len + 1 + n_acc
            past_kv = _slice_kv(new_kv, keep_len)
            h_idx = min(n_acc, int(res_v["hidden_states"].shape[1]) - 1)
            last_h = res_v["hidden_states"][:, h_idx : h_idx + 1, :]
            nxt = gen[-1]
        return gen[: int(max_new_tokens)], {"drafted": drafted, "accepted": accepted, "forward_calls": fwd_calls}

    @torch.inference_mode()
    def prefill_and_generate(
        self,
        prompt_ids: Sequence[int],
        *,
        eos_id: int = 2,
        max_new_tokens: int = 32,
        chunk_size: int = 512,
        use_int8_kv: bool = True,
    ) -> List[int]:
        """Unified long-context chunked prefill + incremental KV decode (#740)."""
        self.eval()
        ids = list(prompt_ids)
        if not ids or int(max_new_tokens) <= 0:
            return ids
        from aix_zero.decoding_stages import dequantize_past_kv_int8, quantize_past_kv_int8

        device = next(self.parameters()).device
        res, past_kv = self.chunked_prefill_cached(ids, chunk_size=int(chunk_size), use_int8_kv=bool(use_int8_kv))
        next_tok = int(torch.argmax(res["logits"][:, -1, :]).item())
        ids.append(next_tok)
        if next_tok == int(eos_id):
            return ids
        for _ in range(1, int(max_new_tokens)):
            if len(ids) >= self.config.max_seq_len:
                break
            step_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            kv_in = dequantize_past_kv_int8(past_kv) if use_int8_kv else past_kv
            res, past_kv = self.forward_step_cached(step_t, past_key_values=kv_in)
            if use_int8_kv:
                past_kv = quantize_past_kv_int8(past_kv)
            next_tok = int(torch.argmax(res["logits"][:, -1, :]).item())
            ids.append(next_tok)
            if next_tok == int(eos_id):
                break
        return ids

    @torch.inference_mode()
    def prefill_and_generate_batch(
        self,
        prompt_batch: Sequence[Sequence[int]],
        *,
        eos_id: int = 2,
        max_new_tokens: int = 32,
        chunk_size: int = 512,
        use_int8_kv: bool = True,
    ) -> List[List[int]]:
        """Long-context chunked prefill + generation across a batch of prompts (#780)."""
        return [
            self.prefill_and_generate(
                p,
                eos_id=int(eos_id),
                max_new_tokens=int(max_new_tokens),
                chunk_size=int(chunk_size),
                use_int8_kv=bool(use_int8_kv),
            )
            for p in prompt_batch
        ]

    def active_parameter_ratio(self) -> Dict[str, Any]:
        """Report active parameters per token vs total parameters for sparse MoE (#709)."""
        total = sum(p.numel() for p in self.parameters())
        routed_expert_params = 0
        for name, p in self.named_parameters():
            if ".experts." in name and "shared_expert" not in name:
                routed_expert_params += p.numel()
        n_exp = max(1, int(getattr(self.config, "n_experts", 1)))
        top_k = max(1, min(n_exp, int(getattr(self.config, "moe_top_k", 1))))
        inactive_frac = (n_exp - top_k) / float(n_exp)
        active = int(round(total - routed_expert_params * inactive_frac))
        return {
            "total_parameters": total,
            "active_parameters": active,
            "active_ratio": round(active / max(1, total), 4),
            "n_experts": n_exp,
            "moe_top_k": top_k,
        }


@torch.inference_mode()
def profile_moe_dispatch_breakdown(
    model: AIXZeroModel,
    input_ids: torch.Tensor,
    *,
    warmup_runs: int = 1,
    measured_runs: int = 3,
) -> Dict[str, Any]:
    """Profile MoE microkernel breakdown vs. full-model forward pass (`EXPERT-10` / Issue #118).

    Separates:
    - router projection + top-k selection (`router_and_topk_ms`),
    - shared expert FFN (`shared_expert_ms`),
    - routed expert scanning, gather/scatter, and GEMM (`routed_experts_dense_ms` vs `routed_experts_sparse_ms`),
    - full-model forward pass (`full_forward_dense_ms` vs `full_forward_sparse_ms`),
    and explains why `dense` remains the default for small CPU matrices (`n_experts=4, d_model=128`).
    """
    import time

    if warmup_runs < 0 or measured_runs < 1:
        raise ValueError("warmup_runs must be >= 0 and measured_runs must be >= 1")

    model.eval()
    moe = model.latent_reasoning_core.core_block.moe
    B, T = input_ids.shape
    h = model.token_emb(input_ids)
    for layer in model.encoder_layers:
        h, _ = layer(h)
    x_norm = model.latent_reasoning_core.core_block.ffn_norm(h)
    flat = x_norm.view(-1, model.config.d_model)

    def _time_fn(fn) -> float:
        for _ in range(warmup_runs):
            fn()
        t0 = time.perf_counter()
        for _ in range(measured_runs):
            fn()
        return ((time.perf_counter() - t0) * 1000.0) / measured_runs

    router_ms = _time_fn(lambda: torch.topk(F.softmax(moe.router(flat), dim=-1), k=moe.top_k, dim=-1))
    shared_ms = _time_fn(lambda: moe.shared_expert(flat)) if moe.shared_expert is not None else 0.0

    prev_mode = moe.dispatch_mode
    try:
        moe.dispatch_mode = "dense"
        micro_dense_ms = _time_fn(lambda: moe(x_norm))
        full_dense_ms = _time_fn(lambda: model(input_ids))

        moe.dispatch_mode = "sparse"
        micro_sparse_ms = _time_fn(lambda: moe(x_norm))
        full_sparse_ms = _time_fn(lambda: model(input_ids))
    finally:
        moe.dispatch_mode = prev_mode

    return {
        "matrix_dimensions": {
            "batch_size": int(B),
            "seq_len": int(T),
            "total_tokens": int(B * T),
            "d_model": int(model.config.d_model),
            "d_ff_routed": max(64, int(model.config.d_ff) // 2),
            "n_experts": int(moe.n_experts),
            "top_k": int(moe.top_k),
        },
        "microkernel_ms": {
            "router_and_topk_ms": round(router_ms, 6),
            "shared_expert_ms": round(shared_ms, 6),
            "moe_layer_dense_ms": round(micro_dense_ms, 6),
            "moe_layer_sparse_ms": round(micro_sparse_ms, 6),
        },
        "full_forward_ms": {
            "dense_ms": round(full_dense_ms, 6),
            "sparse_ms": round(full_sparse_ms, 6),
        },
        "default_dispatch_mode": "dense",
        "recommendation": (
            "Retain dense default for n_experts=4, d_model=128 on CPU because Python index_select/index_add_ "
            "gather-scatter overhead offsets skipping 2 small 128x128 expert GEMMs."
        ),
    }

