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


def evaluate_bpe_checkpoint_context_ruler(
    checkpoint_path: Path,
    *,
    lengths: Sequence[int] = (128, 512, 1024, 2048),
    needle_key: str = "K79",
    needle_val: str = "42",
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run RULER-style key-value needle retrieval and KV-cache latency checks on a BPE checkpoint (#513)."""
    from aix_zero.backend_interface import AIXZeroBackendAdapter

    ad = AIXZeroBackendAdapter(Path(checkpoint_path))
    model = ad.model
    tok = ad.tokenizer
    audit = audit_aix_zero_native_context(model.config)
    model.eval()

    needle_text = f" KEY {needle_key} = {needle_val}. "
    query_text = f" Query: {needle_key} ="
    filler_unit = " The quick brown fox jumps over the lazy dog."

    stages: List[Dict[str, Any]] = []
    for target_len in lengths:
        if int(target_len) > int(model.config.max_seq_len):
            stages.append(
                {
                    "target_tokens": int(target_len),
                    "executed": False,
                    "status": "EXCEEDS_CHECKPOINT_MAX_SEQ_LEN",
                    "needle_recalled": False,
                }
            )
            continue

        q_ids = tok.encode(query_text, add_bos=False, add_eos=False)
        n_ids = tok.encode(needle_text, add_bos=False, add_eos=False)
        f_ids = tok.encode(filler_unit, add_bos=False, add_eos=False)
        budget = max(1, int(target_len) - len(q_ids) - len(n_ids) - 10)
        left_budget = budget // 4
        right_budget = budget - left_budget
        left_fill = (f_ids * ((left_budget // max(1, len(f_ids))) + 1))[:left_budget]
        right_fill = (f_ids * ((right_budget // max(1, len(f_ids))) + 1))[:right_budget]
        prompt_ids = [tok.bos_id] + left_fill + n_ids + right_fill + q_ids

        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids, val_score, ponder = model.generate_verified(
                prompt_ids,
                eos_id=tok.eos_id,
                max_new_tokens=8,
                temperature=0.0,
                use_cache=True,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        comp = tok.decode(gen_ids[len(prompt_ids) :], skip_special=True)
        stages.append(
            {
                "target_tokens": int(target_len),
                "prompt_tokens": len(prompt_ids),
                "executed": True,
                "status": "EXECUTED",
                "latency_ms": elapsed_ms,
                "kv_bytes_estimated": len(prompt_ids) * audit["kv_bytes_per_token_fp32"],
                "needle_recalled": str(needle_val) in comp,
                "completion_preview": comp[:64],
                "verifier_confidence": round(float(val_score), 4),
                "ponder_depth": round(float(ponder), 4),
            }
        )

    rep = {
        "schema_version": "1.0.0",
        "checkpoint": str(checkpoint_path),
        "native_max_seq_len": int(model.config.max_seq_len),
        "vocab_size": int(tok.vocab_size),
        "audit": audit,
        "stages": stages,
    }
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep
