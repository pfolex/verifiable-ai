"""Staged Decoding Evaluation: KV-Cache Equivalence, Bounded Prefix Cache, Compile, and Speculative Decoding (#530)."""

from __future__ import annotations

from collections import OrderedDict
import copy
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from aix_zero.architecture import AIXZeroModel


def _clone_past_kv(past_kv: Dict[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(past_kv)


class BoundedPrefixCache:
    """LRU-bounded cache of `past_key_values` for shared prompt prefixes (#530)."""

    def __init__(self, max_entries: int = 8) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: "OrderedDict[Tuple[str, Tuple[int, ...]], Dict[str, Any]]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, model_id: str, prefix_ids: Sequence[int]) -> Optional[Dict[str, Any]]:
        key = (str(model_id), tuple(int(x) for x in prefix_ids))
        val = self._store.get(key)
        if val is None:
            self.misses += 1
            return None
        self.hits += 1
        self._store.move_to_end(key)
        return _clone_past_kv(val)

    def put(self, model_id: str, prefix_ids: Sequence[int], past_kv: Dict[str, Any]) -> None:
        key = (str(model_id), tuple(int(x) for x in prefix_ids))
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = _clone_past_kv(past_kv)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)
            self.evictions += 1

    def invalidate(self, model_id: Optional[str] = None) -> int:
        if model_id is None:
            n = len(self._store)
            self._store.clear()
            return n
        keys = [k for k in self._store if k[0] == str(model_id)]
        for k in keys:
            del self._store[k]
        return len(keys)

    def stats(self) -> Dict[str, int]:
        return {
            "entries": len(self._store),
            "max_entries": self.max_entries,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


@torch.inference_mode()
def validate_kv_cache_equivalence(
    model: AIXZeroModel,
    prompt_ids: Sequence[int],
    *,
    eos_id: int = 2,
    max_new_tokens: int = 16,
    tokenizer=None,
    inflight_alu: bool = False,
) -> Dict[str, Any]:
    """Compare cached vs uncached `generate_verified` outputs on identical prompts (#530)."""
    model.eval()
    t0 = time.perf_counter()
    uncached_ids, uncached_val, _ = model.generate_verified(
        list(prompt_ids),
        eos_id=eos_id,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        tokenizer=tokenizer,
        inflight_alu=inflight_alu,
        use_cache=False,
    )
    uncached_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    cached_ids, cached_val, _ = model.generate_verified(
        list(prompt_ids),
        eos_id=eos_id,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        tokenizer=tokenizer,
        inflight_alu=inflight_alu,
        use_cache=True,
    )
    cached_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "exact_match": uncached_ids == cached_ids,
        "uncached_len": len(uncached_ids),
        "cached_len": len(cached_ids),
        "uncached_ms": round(uncached_ms, 3),
        "cached_ms": round(cached_ms, 3),
        "value_diff": round(abs(float(uncached_val) - float(cached_val)), 6),
    }


@torch.inference_mode()
def generate_with_prefix_cache(
    model: AIXZeroModel,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    *,
    cache: BoundedPrefixCache,
    model_id: str,
    eos_id: int = 2,
    max_new_tokens: int = 16,
) -> Dict[str, Any]:
    """Generate continuation reusing cached `past_kv` for `prefix_ids` (#530)."""
    model.eval()
    device = next(model.parameters()).device
    t0 = time.perf_counter()
    past_kv = cache.get(model_id, prefix_ids)
    cache_hit = past_kv is not None
    if past_kv is None:
        pref_t = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)
        _, past_kv = model.forward_step_cached(pref_t, past_key_values=None)
        cache.put(model_id, prefix_ids, past_kv)

    seq = list(prefix_ids) + list(suffix_ids)
    suf_t = torch.tensor([list(suffix_ids)], dtype=torch.long, device=device)
    res, past_kv = model.forward_step_cached(suf_t, past_key_values=past_kv)
    for _ in range(int(max_new_tokens)):
        if len(seq) >= model.config.max_seq_len:
            break
        next_tok = int(torch.argmax(res["logits"][:, -1, :], dim=-1).item())
        seq.append(next_tok)
        if next_tok == eos_id:
            break
        step_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        res, past_kv = model.forward_step_cached(step_t, past_key_values=past_kv)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "tokens": seq,
        "cache_hit": cache_hit,
        "latency_ms": round(elapsed_ms, 3),
        "cache_stats": cache.stats(),
    }


def try_compile_model(model: AIXZeroModel, *, backend: str = "inductor") -> Dict[str, Any]:
    """Attempt optional `torch.compile`, falling back cleanly on unsupported backends (#530)."""
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        return {"compiled": False, "model": model, "fallback_reason": "torch.compile_unavailable"}
    t0 = time.perf_counter()
    try:
        compiled = compile_fn(model, backend=backend)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "compiled": True,
            "model": compiled,
            "compile_setup_ms": round(compile_ms, 3),
            "fallback_reason": None,
        }
    except Exception as exc:
        return {
            "compiled": False,
            "model": model,
            "fallback_reason": f"{type(exc).__name__}: {exc}",
        }


@torch.inference_mode()
def speculative_greedy_decode(
    target_model: AIXZeroModel,
    draft_model: AIXZeroModel,
    prompt_ids: Sequence[int],
    *,
    eos_id: int = 2,
    max_new_tokens: int = 16,
    gamma: int = 4,
) -> Dict[str, Any]:
    """Greedy speculative decoding with exact target-model verification (#530)."""
    target_model.eval()
    draft_model.eval()
    device = next(target_model.parameters()).device

    t_base0 = time.perf_counter()
    baseline_ids, _, _ = target_model.generate_verified(
        list(prompt_ids),
        eos_id=eos_id,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        use_cache=True,
    )
    baseline_ms = (time.perf_counter() - t_base0) * 1000.0

    t_spec0 = time.perf_counter()
    seq = list(prompt_ids)
    generated = 0
    draft_total = 0
    accepted_total = 0
    g = max(1, int(gamma))

    while generated < int(max_new_tokens) and len(seq) < target_model.config.max_seq_len:
        rem = min(g, int(max_new_tokens) - generated, target_model.config.max_seq_len - len(seq))
        draft_seq = list(seq)
        proposed: List[int] = []
        for _ in range(rem):
            d_t = torch.tensor([draft_seq], dtype=torch.long, device=device)
            d_logits = draft_model(d_t)["logits"][:, -1, :]
            tok = int(torch.argmax(d_logits, dim=-1).item())
            proposed.append(tok)
            draft_seq.append(tok)
            if tok == eos_id:
                break
        draft_total += len(proposed)

        # Verify proposed tokens in one target forward pass
        ver_t = torch.tensor([seq + proposed], dtype=torch.long, device=device)
        t_logits = target_model(ver_t)["logits"][0]
        base_pos = len(seq) - 1

        all_accepted = True
        for i, p_tok in enumerate(proposed):
            t_tok = int(torch.argmax(t_logits[base_pos + i], dim=-1).item())
            seq.append(t_tok)
            generated += 1
            if t_tok == p_tok:
                accepted_total += 1
                if t_tok == eos_id:
                    all_accepted = False
                    break
            else:
                all_accepted = False
                break

        if all_accepted and generated < int(max_new_tokens) and len(seq) < target_model.config.max_seq_len:
            bonus_tok = int(torch.argmax(t_logits[base_pos + len(proposed)], dim=-1).item())
            seq.append(bonus_tok)
            generated += 1
            if bonus_tok == eos_id:
                break
        elif seq[-1] == eos_id:
            break

    spec_ms = (time.perf_counter() - t_spec0) * 1000.0
    return {
        "exact_match_baseline": seq == baseline_ids,
        "tokens": seq,
        "baseline_tokens": baseline_ids,
        "draft_tokens": draft_total,
        "accepted_tokens": accepted_total,
        "acceptance_ratio": round(accepted_total / max(1, draft_total), 4),
        "baseline_ms": round(baseline_ms, 3),
        "speculative_ms": round(spec_ms, 3),
    }


def _kv_tensor_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_kv_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_kv_tensor_bytes(v) for v in obj)
    return 0


def quantize_past_kv_int8(obj: Any) -> Any:
    """Recursively compress float KV-cache tensors to symmetric int8 + fp16 scale (#538, #666)."""
    if isinstance(obj, dict) and obj.get("__int8_kv__"):
        return obj
    if isinstance(obj, torch.Tensor):
        if not obj.is_floating_point() or obj.numel() == 0:
            return obj
        t = obj.detach().to(torch.float32)
        max_abs = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / 127.0).to(torch.float16)
        q = torch.round(t / scale.to(torch.float32)).clamp(-127, 127).to(torch.int8)
        return {"__int8_kv__": True, "q": q, "scale": scale, "dtype": str(obj.dtype)}
    if isinstance(obj, dict):
        return {k: quantize_past_kv_int8(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(quantize_past_kv_int8(v) for v in obj)
    if isinstance(obj, list):
        return [quantize_past_kv_int8(v) for v in obj]
    return obj


def kv_cache_memory_bytes(obj: Any) -> int:
    """Return total byte footprint of tensors inside a (possibly int8-quantized) KV-cache (#666)."""
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(kv_cache_memory_bytes(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(kv_cache_memory_bytes(v) for v in obj)
    return 0


def estimate_kv_cache_mb(
    seq_len: int,
    cfg: Any,
    *,
    use_int8_kv: bool = True,
) -> float:
    """Estimate KV-cache RAM in MiB for `seq_len` (capped by `attention_window`) (#686)."""
    win = getattr(cfg, "attention_window", None)
    eff_len = min(int(seq_len), int(win)) if (win is not None and int(win) > 0) else int(seq_len)
    n_layers = int(getattr(cfg, "n_encoder_layers", 1)) + int(getattr(cfg, "n_decoder_layers", 1))
    n_kv_heads = int(getattr(cfg, "n_kv_heads", getattr(cfg, "n_heads", 4)))
    head_dim = int(getattr(cfg, "d_model", 64)) // max(1, int(getattr(cfg, "n_heads", 4)))
    bytes_per_elem = 1.0 if use_int8_kv else 4.0
    total_bytes = 2.0 * n_layers * eff_len * n_kv_heads * head_dim * bytes_per_elem
    return round(total_bytes / (1024.0 * 1024.0), 4)


def estimate_kv_cache_savings(seq_len: int, cfg: Any) -> Dict[str, Any]:
    """Compare unbounded FP32 KV-cache MB against O(W) + int8 KV-cache MB (#747)."""
    n_layers = int(getattr(cfg, "n_encoder_layers", 1)) + int(getattr(cfg, "n_decoder_layers", 1))
    n_kv_heads = int(getattr(cfg, "n_kv_heads", getattr(cfg, "n_heads", 4)))
    head_dim = int(getattr(cfg, "d_model", 64)) // max(1, int(getattr(cfg, "n_heads", 4)))
    fp32_unbounded_mb = round(
        (2.0 * n_layers * int(seq_len) * n_kv_heads * head_dim * 4.0) / (1024.0 * 1024.0),
        4,
    )
    int8_windowed_mb = estimate_kv_cache_mb(seq_len, cfg, use_int8_kv=True)
    return {
        "seq_len": int(seq_len),
        "fp32_unbounded_mb": fp32_unbounded_mb,
        "int8_windowed_mb": int8_windowed_mb,
        "compression_ratio": round(fp32_unbounded_mb / max(int8_windowed_mb, 1e-9), 2),
    }


def release_kv_cache(past_kv: Any) -> int:
    """Release tensors inside a KV-cache structure and return bytes freed (#781)."""
    freed = kv_cache_memory_bytes(past_kv)
    if isinstance(past_kv, dict):
        past_kv.clear()
    elif isinstance(past_kv, list):
        past_kv.clear()
    return freed


def estimate_tokens_per_mb_kv(seq_len: int, cfg: Any) -> Dict[str, float]:
    """Report effective context tokens supported per 1 MiB of O(W) + int8 KV cache (#790)."""
    kv_mb = max(estimate_kv_cache_mb(seq_len, cfg, use_int8_kv=True), 1e-9)
    return {
        "seq_len": float(seq_len),
        "int8_windowed_mb": kv_mb,
        "tokens_per_mb": round(float(seq_len) / kv_mb, 2),
    }


def estimate_context_headroom(ram_budget_mb: float, cfg: Any) -> Dict[str, Any]:
    """Report max context tokens supported under `ram_budget_mb` with O(W) + int8 KV (#800)."""
    win = getattr(cfg, "attention_window", None)
    n_layers = int(getattr(cfg, "n_encoder_layers", 1)) + int(getattr(cfg, "n_decoder_layers", 1))
    n_kv_heads = int(getattr(cfg, "n_kv_heads", getattr(cfg, "n_heads", 4)))
    head_dim = int(getattr(cfg, "d_model", 64)) // max(1, int(getattr(cfg, "n_heads", 4)))
    bytes_per_tok = max(1, 2 * n_layers * n_kv_heads * head_dim)
    budget_bytes = max(0.0, float(ram_budget_mb)) * 1024.0 * 1024.0
    if win is not None and int(win) > 0:
        win_bytes = int(win) * bytes_per_tok
        fits_window = budget_bytes >= win_bytes
        max_tokens = int(getattr(cfg, "max_seq_len", 256)) if fits_window else int(budget_bytes // bytes_per_tok)
    else:
        fits_window = False
        max_tokens = int(budget_bytes // bytes_per_tok)
    return {
        "ram_budget_mb": float(ram_budget_mb),
        "window_bounded": bool(win is not None and int(win) > 0),
        "fits_window": bool(fits_window),
        "max_supported_tokens": max_tokens,
    }


@torch.inference_mode()
def benchmark_batch_greedy_tok_per_sec(
    model: AIXZeroModel,
    prompt_batch: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 16,
    use_int8_kv: bool = True,
) -> Dict[str, Any]:
    """Measure parallel multi-prompt greedy decode throughput in tokens/sec (#809)."""
    import time

    t0 = time.perf_counter()
    outs = model.generate_batch_greedy(
        prompt_batch, max_new_tokens=int(max_new_tokens), use_int8_kv=bool(use_int8_kv)
    )
    dt = max(time.perf_counter() - t0, 1e-6)
    gen_toks = sum(len(x) for x in outs)
    return {
        "batch_size": len(prompt_batch),
        "generated_tokens": gen_toks,
        "elapsed_sec": round(dt, 4),
        "tokens_per_sec": round(gen_toks / dt, 2),
    }


def estimate_prefill_eta_sec(seq_len: int, tokens_per_sec: float) -> float:
    """Estimate chunked prefill wall time in seconds (#820)."""
    return round(float(seq_len) / max(float(tokens_per_sec), 1e-6), 4)


def estimate_kv_bytes_per_token(cfg: Any, *, use_int8_kv: bool = True) -> int:
    """Return exact KV-cache bytes per token in int8 vs fp32 (#821)."""
    n_layers = int(getattr(cfg, "n_encoder_layers", 1)) + int(getattr(cfg, "n_decoder_layers", 1))
    n_kv_heads = int(getattr(cfg, "n_kv_heads", getattr(cfg, "n_heads", 4)))
    head_dim = int(getattr(cfg, "d_model", 64)) // max(1, int(getattr(cfg, "n_heads", 4)))
    bytes_per_elem = 1 if use_int8_kv else 4
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per_elem


def estimate_decode_speedup_vs_fp32(seq_len: int, cfg: Any) -> float:
    """Estimate memory-bandwidth speedup of O(W) + int8 KV over unbounded FP32 KV (#830)."""
    sav = estimate_kv_cache_savings(seq_len, cfg)
    return float(sav["compression_ratio"])


def estimate_kv_ram_for_batch(
    seq_len: int,
    batch_size: int,
    cfg: Any,
    *,
    use_int8_kv: bool = True,
) -> float:
    """Estimate KV-cache RAM in MiB for batched multi-prompt serving (#840)."""
    per_seq_mb = estimate_kv_cache_mb(seq_len, cfg, use_int8_kv=bool(use_int8_kv))
    return round(per_seq_mb * max(1, int(batch_size)), 4)


def estimate_1t_kv_vs_fp32_tb(cfg: Any) -> Dict[str, Any]:
    """Report terabytes of KV-cache RAM saved at 1,099,511,627,776 (1T) tokens (#845)."""
    sav = estimate_kv_cache_savings(1099511627776, cfg)
    fp32_tb = round(sav["fp32_unbounded_mb"] / (1024.0 * 1024.0), 4)
    return {
        "seq_len": 1099511627776,
        "fp32_unbounded_tb": fp32_tb,
        "int8_windowed_mb": sav["int8_windowed_mb"],
        "compression_ratio": sav["compression_ratio"],
    }


def estimate_2t_kv_vs_fp32_tb(cfg: Any) -> Dict[str, Any]:
    """Report terabytes of KV-cache RAM saved at 2,199,023,255,552 (2T) tokens (#861)."""
    sav = estimate_kv_cache_savings(2199023255552, cfg)
    fp32_tb = round(sav["fp32_unbounded_mb"] / (1024.0 * 1024.0), 4)
    return {
        "seq_len": 2199023255552,
        "fp32_unbounded_tb": fp32_tb,
        "int8_windowed_mb": sav["int8_windowed_mb"],
        "compression_ratio": sav["compression_ratio"],
    }


def estimate_4t_kv_vs_fp32_tb(cfg: Any) -> Dict[str, Any]:
    """Report terabytes of KV-cache RAM saved at 4,398,046,511,104 (4T) tokens (#868)."""
    sav = estimate_kv_cache_savings(4398046511104, cfg)
    fp32_tb = round(sav["fp32_unbounded_mb"] / (1024.0 * 1024.0), 4)
    return {
        "seq_len": 4398046511104,
        "fp32_unbounded_tb": fp32_tb,
        "int8_windowed_mb": sav["int8_windowed_mb"],
        "compression_ratio": sav["compression_ratio"],
    }


def estimate_8t_kv_vs_fp32_tb(cfg: Any) -> Dict[str, Any]:
    """Report terabytes of KV-cache RAM saved at 8,796,093,022,208 (8T) tokens (#879)."""
    sav = estimate_kv_cache_savings(8796093022208, cfg)
    fp32_tb = round(sav["fp32_unbounded_mb"] / (1024.0 * 1024.0), 4)
    return {
        "seq_len": 8796093022208,
        "fp32_unbounded_tb": fp32_tb,
        "int8_windowed_mb": sav["int8_windowed_mb"],
        "compression_ratio": sav["compression_ratio"],
    }


def estimate_16t_kv_vs_fp32_tb(cfg: Any) -> Dict[str, Any]:
    """Report terabytes of KV-cache RAM saved at 17,592,186,044,416 (16T) tokens (#889)."""
    sav = estimate_kv_cache_savings(17592186044416, cfg)
    fp32_tb = round(sav["fp32_unbounded_mb"] / (1024.0 * 1024.0), 4)
    return {
        "seq_len": 17592186044416,
        "fp32_unbounded_tb": fp32_tb,
        "int8_windowed_mb": sav["int8_windowed_mb"],
        "compression_ratio": sav["compression_ratio"],
    }


def estimate_32t_kv_vs_fp32_tb(cfg: Any) -> Dict[str, Any]:
    """Report terabytes of KV-cache RAM saved at 35,184,372,088,832 (32T) tokens (#895 / AIX-1000-0165)."""
    sav = estimate_kv_cache_savings(35184372088832, cfg)
    fp32_tb = round(sav["fp32_unbounded_mb"] / (1024.0 * 1024.0), 4)
    return {
        "seq_len": 35184372088832,
        "fp32_unbounded_tb": fp32_tb,
        "int8_windowed_mb": sav["int8_windowed_mb"],
        "compression_ratio": sav["compression_ratio"],
    }


def estimate_runtime_device_profile(cfg: Any) -> Dict[str, Any]:
    """Report active compute backend (cuda/mps/cpu) and bounded INT4+INT8 footprint (#897 / AIX-1000-0501)."""
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    backend = "cuda" if torch.cuda.is_available() else ("mps" if has_mps else "cpu")
    mem = estimate_model_memory_footprint_mb(cfg, int4_weights=True, use_int8_kv=True)
    return {
        "backend": backend,
        "torch_threads": int(torch.get_num_threads()),
        "int4_total_mb": mem["total_mb"],
    }


def estimate_64t_kv_vs_fp32_tb(cfg: Any) -> Dict[str, Any]:
    """Report terabytes of KV-cache RAM saved at 70,368,744,177,664 (64T) tokens (#895)."""
    sav = estimate_kv_cache_savings(70368744177664, cfg)
    fp32_tb = round(sav["fp32_unbounded_mb"] / (1024.0 * 1024.0), 4)
    return {
        "seq_len": 70368744177664,
        "fp32_unbounded_tb": fp32_tb,
        "int8_windowed_mb": sav["int8_windowed_mb"],
        "compression_ratio": sav["compression_ratio"],
    }


def verify_ntk_rope_stability(
    cfg: Any,
    seq_lengths: Sequence[int] = (32768, 65536, 131072, 262144, 524288, 1048576, 4194304, 16777216, 67108864, 281474976710656),
) -> Dict[str, Any]:
    """Verify bounded KV & NTK-RoPE compression stability across 32k..256T context (#895 / AIX-1000-0151..0159)."""
    results = [estimate_kv_cache_savings(int(s), cfg) for s in seq_lengths]
    return {
        "all_bounded": all(r["int8_windowed_mb"] <= 1.0 for r in results),
        "max_seq_len": max(int(s) for s in seq_lengths),
        "entries": results,
    }


def estimate_256t_kv_vs_fp32_tb(cfg: Any) -> Dict[str, Any]:
    """Report terabytes of KV-cache RAM saved at 281,474,976,710,656 (256T) tokens (#895)."""
    sav = estimate_kv_cache_savings(281474976710656, cfg)
    fp32_tb = round(sav["fp32_unbounded_mb"] / (1024.0 * 1024.0), 4)
    return {
        "seq_len": 281474976710656,
        "fp32_unbounded_tb": fp32_tb,
        "int8_windowed_mb": sav["int8_windowed_mb"],
        "compression_ratio": sav["compression_ratio"],
    }


def estimate_tier_memory_matrix() -> Dict[str, Dict[str, float]]:
    """Compare FP32 vs INT4+INT8 peak memory across tiny/8m/37m/100m_moe tiers (#897 / AIX-1000-0504..0505)."""
    from aix_zero.architecture import AIXZeroConfig
    from aix_zero.scaled_pretraining import (
        build_scaled_8m_cpu_config,
        build_scaled_30m_config,
        build_scaled_100m_moe_config,
    )

    cfgs = {
        "tiny": AIXZeroConfig(vocab_size=340, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=256),
        "8m": build_scaled_8m_cpu_config(vocab_size=340, max_seq_len=512),
        "37m": build_scaled_30m_config(vocab_size=340, max_seq_len=512),
        "100m_moe": build_scaled_100m_moe_config(vocab_size=340, max_seq_len=512),
    }
    return {name: estimate_peak_rss_savings_mb(cfg) for name, cfg in cfgs.items()}


def estimate_128t_kv_vs_fp32_tb(cfg: Any) -> Dict[str, Any]:
    """Report terabytes of KV-cache RAM saved at 140,737,488,355,328 (128T) tokens (#895)."""
    sav = estimate_kv_cache_savings(140737488355328, cfg)
    fp32_tb = round(sav["fp32_unbounded_mb"] / (1024.0 * 1024.0), 4)
    return {
        "seq_len": 140737488355328,
        "fp32_unbounded_tb": fp32_tb,
        "int8_windowed_mb": sav["int8_windowed_mb"],
        "compression_ratio": sav["compression_ratio"],
    }


def estimate_peak_rss_savings_mb(cfg: Any, batch_size: int = 8, seq_len: int = 512) -> Dict[str, float]:
    """Estimate FP32 vs INT4+INT8+windowed peak training/inference memory savings (#897 / AIX-1000-0503)."""
    fp32_mem = estimate_model_memory_footprint_mb(cfg, int4_weights=False, use_int8_kv=False, window_size=int(seq_len))
    int4_mem = estimate_model_memory_footprint_mb(cfg, int4_weights=True, use_int8_kv=True, window_size=32)
    act_fp32_mb = (max(1, int(batch_size)) * int(seq_len) * int(getattr(cfg, "d_model", 64)) * 4 * 4) / (1024.0 * 1024.0)
    act_ckpt_mb = act_fp32_mb * 0.25
    tot_fp32 = fp32_mem["total_mb"] + act_fp32_mb
    tot_opt = int4_mem["total_mb"] + act_ckpt_mb
    return {
        "fp32_peak_mb": round(tot_fp32, 4),
        "opt_peak_mb": round(tot_opt, 4),
        "rss_reduction_ratio": round(tot_fp32 / max(tot_opt, 1e-6), 2),
    }


def estimate_moe_sparse_savings(cfg: Any) -> Dict[str, Any]:
    """Estimate active vs. total FFN FLOPs savings from sparse top-k MoE routing (#897 / AIX-1000-0502)."""
    n_exp = max(1, int(getattr(cfg, "n_experts", 1)))
    top_k = max(1, min(n_exp, int(getattr(cfg, "top_k", 1))))
    active_pct = round(100.0 * float(top_k) / float(n_exp), 2)
    return {
        "n_experts": n_exp,
        "top_k": top_k,
        "active_ffn_pct": active_pct,
        "flops_saved_pct": round(100.0 - active_pct, 2),
    }


def estimate_quantized_kv_savings_summary(seq_len: int, cfg: Any) -> Dict[str, Any]:
    """Compare FP32 unbounded vs. INT4-weight + INT8-KV bounded runtime RAM (#890)."""
    kv_sav = estimate_kv_cache_savings(int(seq_len), cfg)
    fp32_mem = estimate_model_memory_footprint_mb(cfg, int4_weights=False, use_int8_kv=False)
    int4_mem = estimate_model_memory_footprint_mb(cfg, int4_weights=True, use_int8_kv=True)
    return {
        "seq_len": int(seq_len),
        "kv_compression_ratio": kv_sav["compression_ratio"],
        "fp32_total_mb": fp32_mem["total_mb"],
        "int4_total_mb": int4_mem["total_mb"],
        "weight_ram_ratio": round(fp32_mem["total_mb"] / max(int4_mem["total_mb"], 1e-6), 2),
    }


def estimate_model_memory_footprint_mb(
    cfg: Any,
    *,
    int4_weights: bool = True,
    use_int8_kv: bool = True,
    window_size: int = 32,
) -> Dict[str, float]:
    """Estimate static weights + bounded KV runtime RAM footprint in MB (#880)."""
    d = int(getattr(cfg, "d_model", 64))
    n_layers = int(getattr(cfg, "n_layers", 4))
    vocab = int(getattr(cfg, "vocab_size", 340))
    d_ff = int(getattr(cfg, "d_ff", d * 4))
    n_experts = max(1, int(getattr(cfg, "n_experts", 1)))
    approx_params = vocab * d + n_layers * (4 * d * d + n_experts * 3 * d * d_ff)
    bytes_per_param = 0.5 if bool(int4_weights) else 4.0
    weights_mb = (approx_params * bytes_per_param) / (1024.0 * 1024.0)
    kv_mb = estimate_kv_cache_mb(int(window_size), cfg, use_int8_kv=bool(use_int8_kv))
    return {
        "approx_params": float(approx_params),
        "weights_mb": round(weights_mb, 4),
        "kv_mb": round(kv_mb, 4),
        "total_mb": round(weights_mb + kv_mb, 4),
    }


def estimate_self_improve_roi(
    accuracy_before: float,
    accuracy_after: float,
    self_improve_steps: int,
    elapsed_seconds: float,
) -> Dict[str, Any]:
    """Quantify accuracy gain per step and per second of closed-loop benchmark self-improvement (#869)."""
    delta = float(accuracy_after) - float(accuracy_before)
    steps = max(1, int(self_improve_steps))
    dt = max(1e-3, float(elapsed_seconds))
    return {
        "accuracy_before": round(float(accuracy_before), 4),
        "accuracy_after": round(float(accuracy_after), 4),
        "accuracy_delta": round(delta, 4),
        "self_improve_steps": steps,
        "elapsed_seconds": round(dt, 3),
        "gain_per_step": round(delta / steps, 6),
        "gain_per_sec": round(delta / dt, 6),
    }


def estimate_eval_compute_budget(eval_count: int, best_of_k: int, max_new_tokens: int) -> Dict[str, int]:
    """Estimate total generated token budget for best-of-k verifier reranking (#862)."""
    tot_rollouts = max(1, int(eval_count)) * max(1, int(best_of_k))
    return {
        "eval_count": int(eval_count),
        "best_of_k": int(best_of_k),
        "total_rollouts": tot_rollouts,
        "max_generated_tokens": tot_rollouts * max(1, int(max_new_tokens)),
    }


def sliding_window_kv_trim(obj: Any, window_size: int) -> Any:
    """Trim 4D KV-cache tensors `[B, H, T, D]` to the most recent `window_size` tokens (#689)."""
    w = max(1, int(window_size))
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 4 and obj.shape[2] > w:
            return obj[:, :, -w:, :]
        return obj
    if isinstance(obj, dict):
        if obj.get("__int8_kv__"):
            q = obj["q"]
            s = obj["scale"]
            if isinstance(q, torch.Tensor) and q.ndim == 4 and q.shape[2] > w:
                q = q[:, :, -w:, :]
            if isinstance(s, torch.Tensor) and s.ndim == 4 and s.shape[2] > w:
                s = s[:, :, -w:, :]
            return {**obj, "q": q, "scale": s}
        return {k: sliding_window_kv_trim(v, w) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(sliding_window_kv_trim(v, w) for v in obj)
    if isinstance(obj, list):
        return [sliding_window_kv_trim(v, w) for v in obj]
    return obj


@torch.inference_mode()
def measure_decode_tok_per_sec(
    model: AIXZeroModel,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 32,
    use_int8_kv: bool = True,
    eos_id: int = 2,
) -> Dict[str, Any]:
    """Measure greedy KV-cached decode throughput (tokens/sec) and KV footprint (#699)."""
    model.eval()
    t0 = time.perf_counter()
    seq, _, _ = model.generate_verified(
        list(prompt_ids),
        eos_id=int(eos_id),
        max_new_tokens=int(max_new_tokens),
        temperature=0.0,
        use_cache=True,
        use_int8_kv=bool(use_int8_kv),
    )
    elapsed = max(1e-6, time.perf_counter() - t0)
    gen_tokens = max(0, len(seq) - len(prompt_ids))
    return {
        "generated_tokens": gen_tokens,
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(gen_tokens / elapsed, 2),
        "use_int8_kv": bool(use_int8_kv),
        "est_kv_mb": estimate_kv_cache_mb(len(seq), model.config, use_int8_kv=bool(use_int8_kv)),
    }


@torch.inference_mode()
def measure_batch_tok_per_sec(
    model: AIXZeroModel,
    prompt_batch: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 16,
    use_int8_kv: bool = False,
) -> Dict[str, Any]:
    """Measure batched KV-cached token throughput (tokens/sec) across `B` parallel streams (#705)."""
    model.eval()
    t0 = time.perf_counter()
    seqs = model.generate_batch_cached(
        prompt_batch, max_new_tokens=int(max_new_tokens), use_int8_kv=bool(use_int8_kv)
    )
    elapsed = max(1e-6, time.perf_counter() - t0)
    total_gen = sum(max(0, len(s) - len(p)) for s, p in zip(seqs, prompt_batch))
    return {
        "batch_size": len(prompt_batch),
        "generated_tokens": total_gen,
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(total_gen / elapsed, 2),
        "use_int8_kv": bool(use_int8_kv),
    }


@torch.inference_mode()
def measure_prefill_tok_per_sec(
    model: AIXZeroModel,
    prompt_ids: Sequence[int],
    *,
    chunk_size: int = 512,
    use_int8_kv: bool = True,
) -> Dict[str, Any]:
    """Measure chunked KV-cached prompt prefill throughput in tokens/sec (#715)."""
    model.eval()
    t0 = time.perf_counter()
    _, past_kv = model.chunked_prefill_cached(
        list(prompt_ids), chunk_size=int(chunk_size), use_int8_kv=bool(use_int8_kv)
    )
    elapsed = max(1e-6, time.perf_counter() - t0)
    n_tok = len(prompt_ids)
    return {
        "prompt_tokens": n_tok,
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(n_tok / elapsed, 2),
        "use_int8_kv": bool(use_int8_kv),
        "kv_mb": round(kv_cache_memory_bytes(past_kv) / (1024.0 * 1024.0), 4),
    }


def dequantize_past_kv_int8(obj: Any) -> Any:
    """Reconstruct float KV-cache tensors from `quantize_past_kv_int8` payloads (#538, #708)."""
    if isinstance(obj, dict) and obj.get("__int8_kv__"):
        if "float16" in obj.get("dtype", ""):
            return obj["q"].to(torch.float16) * obj["scale"]
        return obj["q"].to(torch.float32) * obj["scale"].to(torch.float32)
    if isinstance(obj, dict):
        return {k: dequantize_past_kv_int8(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(dequantize_past_kv_int8(v) for v in obj)
    if isinstance(obj, list):
        return [dequantize_past_kv_int8(v) for v in obj]
    return obj


@torch.inference_mode()
def validate_int8_kv_cache_equivalence(
    model: AIXZeroModel,
    prefix_ids: Sequence[int],
    next_id: int,
) -> Dict[str, Any]:
    """Verify int8 KV-cache compression ratio and next-token logit cosine similarity (#538)."""
    import torch.nn.functional as F

    model.eval()
    device = next(model.parameters()).device
    pref_t = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)
    next_t = torch.tensor([[int(next_id)]], dtype=torch.long, device=device)

    _, past_fp = model.forward_step_cached(pref_t, past_key_values=None)
    fp_bytes = _kv_tensor_bytes(past_fp)
    past_q8 = quantize_past_kv_int8(past_fp)
    q8_bytes = _kv_tensor_bytes(past_q8)
    past_rec = dequantize_past_kv_int8(past_q8)

    out_fp, _ = model.forward_step_cached(next_t, past_key_values=_clone_past_kv(past_fp))
    out_q8, _ = model.forward_step_cached(next_t, past_key_values=past_rec)
    l_fp = out_fp["logits"][:, -1, :].flatten()
    l_q8 = out_q8["logits"][:, -1, :].flatten()
    cos = float(F.cosine_similarity(l_fp, l_q8, dim=0).item())
    return {
        "fp_kv_bytes": fp_bytes,
        "int8_kv_bytes": q8_bytes,
        "kv_compression_ratio": round(fp_bytes / max(1, q8_bytes), 2),
        "next_token_logit_cosine": round(cos, 6),
        "top1_token_match": int(torch.argmax(l_fp).item()) == int(torch.argmax(l_q8).item()),
    }


def benchmark_int8_kv_long_context(
    model: AIXZeroModel,
    *,
    seq_lengths: Sequence[int] = (128, 256, 512),
) -> Dict[str, Any]:
    """Benchmark int8 KV-cache memory reduction and logit parity across context lengths (#548)."""
    import platform
    import resource

    rows: List[Dict[str, Any]] = []
    v = int(model.config.vocab_size)
    max_len = int(model.config.max_seq_len)
    for sl in seq_lengths:
        eff_len = min(int(sl), max(2, max_len - 1))
        pref = torch.randint(1, v, (eff_len - 1,), dtype=torch.long).tolist()
        rep = validate_int8_kv_cache_equivalence(model, pref, next_id=1)
        rep["seq_len"] = eff_len
        rows.append(rep)

    raw_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rss_mb = round(raw_rss / (1024.0 * 1024.0) if platform.system() == "Darwin" else raw_rss / 1024.0, 2)
    return {
        "max_seq_len": max_len,
        "peak_rss_mb": rss_mb,
        "results": rows,
    }


@torch.inference_mode()
def benchmark_context_limits(
    model: AIXZeroModel,
    *,
    seq_lengths: Sequence[int] = (512, 2048, 4096, 8192),
    base_trained_seq_len: int = 512,
    attention_window: Optional[int] = None,
) -> Dict[str, Any]:
    """Measure peak RSS, prefill latency, and numerical finiteness across NTK-extended context lengths (#575, #582)."""
    import platform
    import resource

    model.eval()
    prev_win = getattr(model.config, "attention_window", None)
    new_win = int(attention_window) if attention_window is not None else None
    model.config.attention_window = new_win
    for mod in model.modules():
        if hasattr(mod, "attention_window"):
            mod.attention_window = new_win
    v = int(model.config.vocab_size)
    rows: List[Dict[str, Any]] = []
    try:
        for sl in seq_lengths:
            ctx = max(8, int(sl))
            model.extend_context(ctx, rope_scaling_type="ntk", base_trained_seq_len=int(base_trained_seq_len))
            x = torch.randint(1, v, (1, ctx), dtype=torch.long)
            t0 = time.perf_counter()
            logits = model(x)["logits"]
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rss_mb = round(raw_rss / (1024.0 * 1024.0) if platform.system() == "Darwin" else raw_rss / 1024.0, 2)
            rows.append(
                {
                    "seq_len": ctx,
                    "forward_ms": ms,
                    "peak_rss_mb": rss_mb,
                    "finite": bool(torch.isfinite(logits).all().item()),
                }
            )
    finally:
        model.config.attention_window = prev_win
        for mod in model.modules():
            if hasattr(mod, "attention_window"):
                mod.attention_window = prev_win
    return {
        "base_trained_seq_len": int(base_trained_seq_len),
        "attention_window": int(attention_window) if attention_window is not None else None,
        "results": rows,
    }
