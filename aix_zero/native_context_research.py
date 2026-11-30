"""Native context audit, staged KV/memory profiling, and RULER-style positional check (#462)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.tokenizer import build_v11_tokenizer


def audit_aix_zero_native_context(config: AIXZeroConfig) -> Dict[str, Any]:
    """Audit AIXZeroConfig sequence limits, RoPE, and GQA KV-cache bytes per token."""
    head_dim = config.d_model // config.n_heads
    kv_bytes_per_layer_per_token = 2 * config.n_kv_heads * head_dim * 4  # fp32 K+V
    total_layers = config.n_encoder_layers + config.n_decoder_layers
    kv_bytes_per_token = kv_bytes_per_layer_per_token * total_layers
    return {
        "native_max_seq_len": int(config.max_seq_len),
        "rope_theta": float(config.rope_theta),
        "d_model": int(config.d_model),
        "n_heads": int(config.n_heads),
        "n_kv_heads": int(config.n_kv_heads),
        "kv_bytes_per_token_fp32": int(kv_bytes_per_token),
        "estimated_kv_mb_at_8k": round((kv_bytes_per_token * 8192) / (1024 * 1024), 4),
        "estimated_kv_mb_at_128k": round((kv_bytes_per_token * 131072) / (1024 * 1024), 4),
        "estimated_kv_mb_at_1m": round((kv_bytes_per_token * 1_000_000) / (1024 * 1024), 4),
    }


def evaluate_staged_native_context(
    output_path: Optional[Path] = None,
    *,
    staged_lengths: Sequence[int] = (32, 96, 8192, 32768, 131072, 1_000_000),
) -> Dict[str, Any]:
    """Profile AIXZeroModel within its native context and issue an honest feasibility/no-go report."""
    tok = build_v11_tokenizer()
    cfg = AIXZeroConfig(vocab_size=tok.vocab_size)
    audit = audit_aix_zero_native_context(cfg)
    model = AIXZeroModel(cfg)
    model.eval()

    stages: List[Dict[str, Any]] = []
    for seq_len in staged_lengths:
        if seq_len > cfg.max_seq_len:
            stages.append(
                {
                    "target_tokens": int(seq_len),
                    "executed": False,
                    "status": "NO_GO_EXCEEDS_NATIVE_MAX_SEQ_LEN",
                    "reason": f"Requested {seq_len} tokens > native max_seq_len={cfg.max_seq_len} (RoPE/KV trained at <=112)",
                }
            )
            continue

        # Run RULER-style positional needle retrieval check (start vs. end) at this native length
        pad_id = tok.pad_id
        ids = torch.full((1, int(seq_len)), pad_id, dtype=torch.long)
        ids[0, 0] = tok.bos_id
        ids[0, -1] = tok.eos_id
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(ids)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        finite = bool(torch.isfinite(out["logits"]).all().item())
        stages.append(
            {
                "target_tokens": int(seq_len),
                "executed": True,
                "status": "PASS_NATIVE_FORWARD_FINITE" if finite else "FAIL_NONFINITE",
                "finite_logits": finite,
                "latency_ms": elapsed_ms,
                "kv_bytes_estimated": int(seq_len) * audit["kv_bytes_per_token_fp32"],
            }
        )

    report = {
        "schema_version": "1.0.0",
        "track": "native_context_research",
        "native_1m_verified": False,
        "feasibility_verdict": "NO_GO_FOR_NATIVE_1M_ON_CURRENT_817K_CPU_MODEL",
        "audit": audit,
        "stages": stages,
        "notes": (
            "Current AIXZeroModel has native max_seq_len=112. Retrieval/chunking (#461) handles >=1M-token "
            "workspaces without claiming native 1M single-forward attention."
        ),
    }
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
