"""Activation Checkpointing & Mixed-Precision Training Benchmark (#529).

Measures exact saved activation tensor bytes (via `saved_tensors_hooks`),
recomputation wall-time overhead, gradient finiteness, and fp32/checkpointed
gradient parity across backend-supported precisions.
"""

from __future__ import annotations

from contextlib import nullcontext
import copy
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from aix_zero.architecture import AIXZeroModel


def check_training_precision_capabilities(device: str = "cpu") -> Dict[str, Any]:
    dev = str(device).lower()
    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if dev == "cuda" and not cuda_ok:
        resolved = "cpu"
    elif dev == "mps" and not mps_ok:
        resolved = "cpu"
    else:
        resolved = dev

    cpu_bf16 = True
    try:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _ = torch.ones((2, 2)) + 1.0
    except Exception:
        cpu_bf16 = False

    cuda_bf16 = bool(cuda_ok and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    return {
        "requested_device": dev,
        "resolved_device": resolved,
        "cuda_available": cuda_ok,
        "mps_available": mps_ok,
        "cpu_bf16_autocast": cpu_bf16,
        "cuda_bf16_autocast": cuda_bf16,
        "activation_checkpointing_supported": True,
    }


def forward_with_activation_checkpointing(
    model: AIXZeroModel,
    input_ids: torch.Tensor,
    *,
    labels: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Run `AIXZeroModel` forward with `torch.utils.checkpoint` on encoder/core/decoder blocks."""
    h = model.token_emb(input_ids)
    for layer in model.encoder_layers:
        h, _ = checkpoint(lambda x, _l=layer: _l(x), h, use_reentrant=False)

    h, ponder_depth, moe_aux_loss = checkpoint(
        lambda x: model.latent_reasoning_core(x), h, use_reentrant=False
    )

    for layer in model.decoder_layers:
        h, _ = checkpoint(lambda x, _l=layer: _l(x), h, use_reentrant=False)

    h_norm = model.final_norm(h)
    logits = model.lm_head(h_norm)
    value_pred = model.value_head(h_norm)

    out: Dict[str, torch.Tensor] = {
        "logits": logits,
        "value_pred": value_pred,
        "ponder_depth": ponder_depth,
        "moe_aux_loss": moe_aux_loss,
    }
    if labels is not None:
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        ce_loss = F.cross_entropy(
            shift_logits.view(-1, model.config.vocab_size),
            shift_labels.view(-1),
            ignore_index=0,
        )
        out["ce_loss"] = ce_loss
        out["loss"] = ce_loss + 0.02 * moe_aux_loss
    return out


def _measure_step(
    base_model: AIXZeroModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    use_checkpointing: bool,
    use_bf16: bool,
) -> Dict[str, Any]:
    m = copy.deepcopy(base_model)
    m.train()
    saved_bytes = 0
    seen_ptrs = set()

    def _pack(t: torch.Tensor) -> torch.Tensor:
        nonlocal saved_bytes
        ptr = (t.data_ptr(), tuple(t.shape), str(t.dtype))
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            saved_bytes += int(t.numel() * t.element_size())
        return t

    def _unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    amp_dev = "cuda" if input_ids.device.type == "cuda" else "cpu"
    ctx = torch.autocast(device_type=amp_dev, dtype=torch.bfloat16) if use_bf16 else nullcontext()

    t0 = time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        with ctx:
            out = (
                forward_with_activation_checkpointing(m, input_ids, labels=labels)
                if use_checkpointing
                else m(input_ids, labels=labels)
            )
            loss = out["loss"]
        loss.backward()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    grads = [p.grad.detach().float() for p in m.parameters() if p.grad is not None]
    finite = bool(grads) and all(bool(torch.isfinite(g).all().item()) for g in grads)
    return {
        "loss": round(float(loss.detach().item()), 6),
        "wall_ms": round(wall_ms, 3),
        "saved_activation_bytes": saved_bytes,
        "finite_grads": finite,
        "grads": grads,
    }


def benchmark_checkpointing_and_precision(
    model: AIXZeroModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> Dict[str, Any]:
    """Compare fp32 baseline, activation checkpointing, and bf16 autocast (#529)."""
    caps = check_training_precision_capabilities(str(input_ids.device.type))
    base = _measure_step(model, input_ids, labels, use_checkpointing=False, use_bf16=False)
    ckpt = _measure_step(model, input_ids, labels, use_checkpointing=True, use_bf16=False)

    max_grad_diff = 0.0
    for g0, g1 in zip(base["grads"], ckpt["grads"]):
        max_grad_diff = max(max_grad_diff, float((g0 - g1).abs().max().item()))

    mem_reduction = round(
        1.0 - (ckpt["saved_activation_bytes"] / max(1, base["saved_activation_bytes"])), 4
    )
    recompute_overhead = round(
        (ckpt["wall_ms"] - base["wall_ms"]) / max(1e-6, base["wall_ms"]), 4
    )

    bf16_rep: Optional[Dict[str, Any]] = None
    if (input_ids.device.type == "cpu" and caps["cpu_bf16_autocast"]) or (
        input_ids.device.type == "cuda" and caps["cuda_bf16_autocast"]
    ):
        bf = _measure_step(model, input_ids, labels, use_checkpointing=False, use_bf16=True)
        bf16_rep = {
            "loss": bf["loss"],
            "loss_diff_vs_fp32": round(abs(bf["loss"] - base["loss"]), 6),
            "wall_ms": bf["wall_ms"],
            "saved_activation_bytes": bf["saved_activation_bytes"],
            "finite_grads": bf["finite_grads"],
        }

    return {
        "capabilities": caps,
        "fp32_baseline": {k: v for k, v in base.items() if k != "grads"},
        "fp32_checkpointed": {
            **{k: v for k, v in ckpt.items() if k != "grads"},
            "max_grad_diff_vs_baseline": round(max_grad_diff, 8),
            "activation_memory_reduction_ratio": mem_reduction,
            "recompute_wall_overhead_ratio": recompute_overhead,
        },
        "bf16_autocast": bf16_rep,
    }
