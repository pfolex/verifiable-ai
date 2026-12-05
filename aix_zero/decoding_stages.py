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


@torch.no_grad()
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


@torch.no_grad()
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


@torch.no_grad()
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
