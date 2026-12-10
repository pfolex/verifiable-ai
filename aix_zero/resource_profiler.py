"""Resource Profiling & Verified Evaluation Cache (#523).

Profiles training, inference, loading, verification, and evaluation stages with
cold/warm latency, throughput, peak host/device memory, and cost per successful
task. Caches evaluation results strictly keyed by model, data, scorer, and
settings hashes, while always allowing independent final evaluations.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time
from typing import Any, Callable, Dict, Optional, Sequence

import torch
import torch.nn as nn


def _current_peak_rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux reports kilobytes.
    if platform.system() == "Darwin":
        return round(raw / (1024.0 * 1024.0), 3)
    return round(raw / 1024.0, 3)


def _device_peak_mb(device: Optional[torch.device] = None) -> float:
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 3)
    return 0.0


def hash_jsonable(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_model_weights(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        t = p.detach().cpu()
        if not t.is_contiguous():
            t = t.contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.to(torch.float32).numpy().tobytes())
    return h.hexdigest()


def compute_eval_cache_key(
    *,
    model_hash: str,
    data_hash: str,
    scorer_hash: str,
    settings: Dict[str, Any],
) -> str:
    return hash_jsonable(
        {
            "model_hash": str(model_hash),
            "data_hash": str(data_hash),
            "scorer_hash": str(scorer_hash),
            "settings": settings,
        }
    )


def profile_stage(
    stage: str,
    fn: Callable[[], Any],
    *,
    num_items: int = 1,
    success_extractor: Optional[Callable[[Any], int]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run `fn` and record latency, throughput, peak RSS, device memory, and cost per success."""
    rss_before = _current_peak_rss_mb()
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    result = fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rss_after = _current_peak_rss_mb()
    successes = int(success_extractor(result)) if success_extractor is not None else None
    ms_per_success = (
        round(elapsed_ms / float(successes), 3)
        if successes is not None and successes > 0
        else None
    )
    return {
        "stage": str(stage),
        "latency_ms": round(elapsed_ms, 3),
        "num_items": int(num_items),
        "throughput_items_per_sec": round(float(num_items) / max(1e-6, elapsed_ms / 1000.0), 3),
        "peak_rss_mb": rss_after,
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 3),
        "device_peak_mb": _device_peak_mb(device),
        "success_count": successes,
        "ms_per_success": ms_per_success,
        "result": result,
    }


class VerifiedEvalCache:
    """Strict hash-keyed evaluation cache with explicit independent-test bypass (#523)."""

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._entries: Dict[str, Dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.independent_runs = 0
        if self.cache_path is not None and self.cache_path.exists():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._entries.update(loaded)
            except Exception:
                pass

    def _persist(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._entries, indent=2), encoding="utf-8")

    def get_or_evaluate(
        self,
        cache_key: str,
        eval_fn: Callable[[], Dict[str, Any]],
        *,
        force_independent: bool = False,
    ) -> Dict[str, Any]:
        if force_independent:
            self.independent_runs += 1
            t0 = time.perf_counter()
            res = eval_fn()
            return {
                "cache_key": cache_key,
                "cache_hit": False,
                "cache_bypassed_independent": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "evaluation": res,
            }

        if cache_key in self._entries:
            self.hits += 1
            return {
                "cache_key": cache_key,
                "cache_hit": True,
                "cache_bypassed_independent": False,
                "latency_ms": 0.0,
                "evaluation": self._entries[cache_key],
            }

        self.misses += 1
        t0 = time.perf_counter()
        res = eval_fn()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._entries[cache_key] = res
        self._persist()
        return {
            "cache_key": cache_key,
            "cache_hit": False,
            "cache_bypassed_independent": False,
            "latency_ms": elapsed_ms,
            "evaluation": res,
        }

    def invalidate(self) -> int:
        n = len(self._entries)
        self._entries.clear()
        self._persist()
        return n

    def stats(self) -> Dict[str, int]:
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "independent_runs": self.independent_runs,
        }


def hardware_identity() -> Dict[str, Any]:
    return {
        "platform": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
    }
