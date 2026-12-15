"""Native group-wise int4 weight-only quantization for AIXZeroModel inference (#522).

Packs symmetric signed 4-bit weights (range [-7, 7]) two nibbles per `uint8` byte
with per-group `float16` scales, cutting `nn.Linear` weight memory by ~5-7x.
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import platform
import time
from typing import Any, Dict, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


_NIBBLE_PAIR_LUT: Optional[torch.Tensor] = None


def _get_nibble_pair_lut(device: torch.device) -> torch.Tensor:
    """Return cached 256x2 float32 LUT mapping each packed uint8 byte to signed (low, high) int4 pairs (#540)."""
    global _NIBBLE_PAIR_LUT
    if _NIBBLE_PAIR_LUT is None:
        b = torch.arange(256, dtype=torch.int32)
        lut = torch.empty((256, 2), dtype=torch.float32)
        lut[:, 0] = (b & 0x0F) - 8
        lut[:, 1] = ((b >> 4) & 0x0F) - 8
        _NIBBLE_PAIR_LUT = lut
    if _NIBBLE_PAIR_LUT.device != device:
        return _NIBBLE_PAIR_LUT.to(device)
    return _NIBBLE_PAIR_LUT


class QuantizedInt4Linear(nn.Module):
    """Drop-in replacement for `nn.Linear` storing packed 4-bit weights + fp16 group scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 32,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = max(2, int(group_size))
        if self.group_size % 2 != 0:
            self.group_size += 1
        self.padded_in = ((self.in_features + self.group_size - 1) // self.group_size) * self.group_size
        self.n_groups = self.padded_in // self.group_size

        self.register_buffer(
            "packed_weight",
            torch.zeros((self.out_features, self.padded_in // 2), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features, self.n_groups), dtype=torch.float16),
        )
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).clone())
        else:
            self.bias = None
        self._cache_weight: bool = False
        self._cached_weight: Optional[torch.Tensor] = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, group_size: int = 32) -> "QuantizedInt4Linear":
        qmod = cls(
            linear.in_features,
            linear.out_features,
            group_size=group_size,
            bias=linear.bias,
        )
        with torch.no_grad():
            w = linear.weight.detach().to(torch.float32).cpu()
            if qmod.padded_in > qmod.in_features:
                w = F.pad(w, (0, qmod.padded_in - qmod.in_features))
            w_grp = w.view(qmod.out_features, qmod.n_groups, qmod.group_size)
            max_abs = w_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scales = (max_abs / 7.0).to(torch.float16)
            scales_f32 = scales.to(torch.float32).clamp(min=1e-8)
            q_signed = torch.round(w_grp / scales_f32).clamp(-7, 7).to(torch.int16)
            q_unsigned = (q_signed + 8).to(torch.uint8).view(qmod.out_features, qmod.padded_in)
            low = q_unsigned[:, 0::2]
            high = q_unsigned[:, 1::2]
            packed = low | (high << 4)
            qmod.packed_weight.copy_(packed)
            qmod.scales.copy_(scales.squeeze(-1))
        return qmod.to(linear.weight.device)

    def dequantize_weight(self, *, use_native: bool = True) -> torch.Tensor:
        if use_native and self.packed_weight.device.type == "cpu":
            from aix_zero.int4_native_kernel import dequantize_int4_native

            native_w = dequantize_int4_native(
                self.packed_weight,
                self.scales,
                in_features=self.in_features,
                group_size=self.group_size,
                dtype=torch.float32,
            )
            if native_w is not None:
                return native_w
        lut = _get_nibble_pair_lut(self.packed_weight.device)
        unpacked = F.embedding(self.packed_weight.int(), lut).view(
            self.out_features, self.n_groups, self.group_size
        )
        w = unpacked * self.scales.to(torch.float32).unsqueeze(-1)
        return w.view(self.out_features, self.padded_in)[:, : self.in_features]

    def _forward_tiled(self, x: torch.Tensor, tile_rows: int = 256) -> torch.Tensor:
        """Tiled row-chunked dequantization + matmul to bound temporary fp32 buffer memory (#540, #656)."""
        from aix_zero.int4_native_kernel import dequantize_int4_native

        use_native = x.device.type == "cpu" and self.packed_weight.device.type == "cpu"
        lut = None if use_native else _get_nibble_pair_lut(self.packed_weight.device)
        outs: List[torch.Tensor] = []
        for start in range(0, self.out_features, tile_rows):
            end = min(self.out_features, start + tile_rows)
            rows = end - start
            w_tile: Optional[torch.Tensor] = None
            if use_native:
                w_tile = dequantize_int4_native(
                    self.packed_weight[start:end],
                    self.scales[start:end],
                    in_features=self.in_features,
                    group_size=self.group_size,
                    dtype=x.dtype,
                )
            if w_tile is None:
                if lut is None:
                    lut = _get_nibble_pair_lut(self.packed_weight.device)
                unpacked = F.embedding(self.packed_weight[start:end].int(), lut).view(
                    rows, self.n_groups, self.group_size
                )
                w_tile = (unpacked * self.scales[start:end].to(torch.float32).unsqueeze(-1)).view(
                    rows, self.padded_in
                )[:, : self.in_features].to(dtype=x.dtype)
            b_tile = self.bias[start:end].to(dtype=x.dtype) if self.bias is not None else None
            outs.append(F.linear(x, w_tile, b_tile))
        return torch.cat(outs, dim=-1)

    def set_weight_cache(self, enabled: bool = True) -> None:
        self._cache_weight = bool(enabled)
        if not self._cache_weight:
            self._cached_weight = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._cache_weight:
            if self._cached_weight is None or self._cached_weight.dtype != x.dtype or self._cached_weight.device != x.device:
                self._cached_weight = self.dequantize_weight().to(dtype=x.dtype, device=x.device)
            w = self._cached_weight
            b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)
        if x.device.type == "cpu" and self.packed_weight.device.type == "cpu" and x.dtype == torch.float32:
            from aix_zero.int4_native_kernel import int4_linear_native

            native_out = int4_linear_native(
                x,
                self.packed_weight,
                self.scales,
                self.bias,
                in_features=self.in_features,
                group_size=self.group_size,
            )
            if native_out is not None:
                return native_out
        if self.out_features >= 1024:
            return self._forward_tiled(x)
        w = self.dequantize_weight().to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def set_int4_weight_cache(model: nn.Module, enabled: bool = True) -> int:
    """Toggle dequantized weight caching across all `QuantizedInt4Linear` modules (#554)."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, QuantizedInt4Linear):
            mod.set_weight_cache(enabled)
            count += 1
    return count


def set_int4_weight_cache_budget(model: nn.Module, *, max_cache_mb: float = 256.0) -> Dict[str, Any]:
    """Selectively enable dequantized weight caching up to `max_cache_mb` (#570)."""
    budget_bytes = max(0, int(float(max_cache_mb) * 1024.0 * 1024.0))
    used_bytes = 0
    cached_layers = 0
    skipped_layers = 0
    for mod in model.modules():
        if isinstance(mod, QuantizedInt4Linear):
            w_bytes = int(mod.out_features) * int(mod.in_features) * 4
            if used_bytes + w_bytes <= budget_bytes:
                mod.set_weight_cache(True)
                used_bytes += w_bytes
                cached_layers += 1
            else:
                mod.set_weight_cache(False)
                skipped_layers += 1
    return {
        "max_cache_mb": float(max_cache_mb),
        "cached_mb": round(used_bytes / (1024.0 * 1024.0), 3),
        "cached_layers": cached_layers,
        "skipped_layers": skipped_layers,
    }


def quantize_aix_model_int4(
    model: nn.Module,
    *,
    group_size: int = 32,
    skip_names: Sequence[str] = ("lm_head",),
) -> Dict[str, Any]:
    """Replace eligible `nn.Linear` layers in-place with `QuantizedInt4Linear` for inference."""
    model.eval()
    fp32_bytes = 0
    int4_bytes = 0
    layers_quantized = 0
    layers_skipped = 0

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        nonlocal fp32_bytes, int4_bytes, layers_quantized, layers_skipped
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                w_bytes = child.weight.numel() * 4
                b_bytes = (child.bias.numel() * 4) if child.bias is not None else 0
                if any(s in full_name for s in skip_names):
                    fp32_bytes += w_bytes + b_bytes
                    int4_bytes += w_bytes + b_bytes
                    layers_skipped += 1
                    continue
                q_child = QuantizedInt4Linear.from_linear(child, group_size=group_size)
                setattr(parent, name, q_child)
                fp32_bytes += w_bytes + b_bytes
                int4_bytes += (
                    q_child.packed_weight.numel()
                    + q_child.scales.numel() * 2
                    + b_bytes
                )
                layers_quantized += 1
            else:
                _recurse(child, full_name)

    _recurse(model)
    ratio = round(fp32_bytes / max(1, int4_bytes), 2)
    return {
        "group_size": int(group_size),
        "layers_quantized": layers_quantized,
        "layers_skipped": layers_skipped,
        "fp32_linear_bytes": fp32_bytes,
        "int4_linear_bytes": int4_bytes,
        "compression_ratio": ratio,
    }


def check_quantization_capabilities(device: str = "cpu") -> Dict[str, Any]:
    """Inspect host/backend quantization capabilities without implicit downloads (#525)."""
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    cuda_ok = bool(torch.cuda.is_available())
    bnb_ok = importlib.util.find_spec("bitsandbytes") is not None
    dev = str(device).lower()
    if dev == "cuda" and not cuda_ok:
        resolved_device = "cpu"
        fallback_reason = "cuda_unavailable"
    elif dev == "mps" and not mps_ok:
        resolved_device = "cpu"
        fallback_reason = "mps_unavailable"
    else:
        resolved_device = dev
        fallback_reason = None

    return {
        "platform": platform.system(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "requested_device": dev,
        "resolved_device": resolved_device,
        "fallback_reason": fallback_reason,
        "cuda_available": cuda_ok,
        "mps_available": mps_ok,
        "bitsandbytes_available": bnb_ok,
        "native_int4_inference": True,
        "native_int4_lora_training": True,
        "qlora_backend": "bitsandbytes_nf4" if (cuda_ok and bnb_ok and resolved_device == "cuda") else "native_int4_lora",
    }


class QuantizedInt4LoRALinear(nn.Module):
    """Frozen int4 base linear layer paired with trainable fp32 LoRA adapters (#525)."""

    def __init__(
        self,
        base: QuantizedInt4Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.rank = max(1, int(rank))
        self.scaling = float(alpha) / float(self.rank)
        self.lora_A = nn.Parameter(
            torch.randn(self.rank, base.in_features, dtype=torch.float32) * (1.0 / (self.rank ** 0.5))
        )
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, dtype=torch.float32))

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 32,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> "QuantizedInt4LoRALinear":
        q_base = QuantizedInt4Linear.from_linear(linear, group_size=group_size)
        return cls(q_base, rank=rank, alpha=alpha).to(linear.weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(dtype=out.dtype)

    def to_merged_linear(self) -> nn.Linear:
        """Fold LoRA delta into dequantized base weights as a standard `nn.Linear` (#568)."""
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=(self.base.bias is not None))
        with torch.no_grad():
            w = self.base.dequantize_weight() + (self.lora_B.detach().to(torch.float32) @ self.lora_A.detach().to(torch.float32)) * self.scaling
            lin.weight.copy_(w)
            if self.base.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.base.bias.detach().to(torch.float32))
        return lin.to(self.lora_A.device)


def merge_int4_lora_to_linear(model: nn.Module) -> int:
    """Replace all `QuantizedInt4LoRALinear` modules in-place with merged `nn.Linear` layers (#568)."""
    merged = 0

    def _recurse(parent: nn.Module) -> None:
        nonlocal merged
        for name, child in list(parent.named_children()):
            if isinstance(child, QuantizedInt4LoRALinear):
                setattr(parent, name, child.to_merged_linear())
                merged += 1
            else:
                _recurse(child)

    _recurse(model)
    return merged


def apply_int4_lora(
    model: nn.Module,
    *,
    group_size: int = 32,
    rank: int = 8,
    alpha: float = 16.0,
    skip_names: Sequence[str] = ("lm_head",),
) -> Dict[str, Any]:
    """Freeze base parameters, quantize Linear layers to int4, and attach trainable LoRA adapters (#525)."""
    for p in model.parameters():
        p.requires_grad_(False)

    fp32_bytes = 0
    int4_bytes = 0
    layers_adapted = 0

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        nonlocal fp32_bytes, int4_bytes, layers_adapted
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                w_bytes = child.weight.numel() * 4
                b_bytes = (child.bias.numel() * 4) if child.bias is not None else 0
                if any(s in full_name for s in skip_names):
                    fp32_bytes += w_bytes + b_bytes
                    int4_bytes += w_bytes + b_bytes
                    continue
                q_lora = QuantizedInt4LoRALinear.from_linear(
                    child, group_size=group_size, rank=rank, alpha=alpha
                )
                setattr(parent, name, q_lora)
                fp32_bytes += w_bytes + b_bytes
                int4_bytes += (
                    q_lora.base.packed_weight.numel()
                    + q_lora.base.scales.numel() * 2
                    + b_bytes
                )
                layers_adapted += 1
            elif isinstance(child, QuantizedInt4Linear):
                if any(s in full_name for s in skip_names):
                    continue
                q_lora = QuantizedInt4LoRALinear(child, rank=rank, alpha=alpha)
                setattr(parent, name, q_lora)
                fp32_bytes += child.out_features * child.in_features * 4
                int4_bytes += child.packed_weight.numel() + child.scales.numel() * 2
                layers_adapted += 1
            else:
                _recurse(child, full_name)

    _recurse(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "qlora_backend": "native_int4_lora",
        "rank": int(rank),
        "alpha": float(alpha),
        "group_size": int(group_size),
        "layers_adapted": layers_adapted,
        "trainable_parameters": trainable,
        "frozen_parameters": total_params - trainable,
        "compression_ratio": round(fp32_bytes / max(1, int4_bytes), 2),
    }


class FP32LoRALinear(nn.Module):
    """FP32 frozen linear base with trainable low-rank LoRA adapters for fast CPU Stage 2."""

    def __init__(self, base: nn.Linear, *, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, int(rank)))
        self.lora_a = nn.Parameter(
            torch.randn(base.in_features, self.rank, device=base.weight.device, dtype=base.weight.dtype) * 0.01
        )
        self.lora_b = nn.Parameter(
            torch.zeros(self.rank, base.out_features, device=base.weight.device, dtype=base.weight.dtype)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a @ self.lora_b) * self.scale

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta = (self.lora_a.detach() @ self.lora_b.detach()).t() * float(self.scale)
        merged.weight.copy_(self.base.weight.detach() + delta.to(self.base.weight.dtype))
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias.detach())
        return merged


def apply_fp32_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    skip_names: Sequence[str] = ("lm_head",),
) -> Dict[str, Any]:
    """Freeze base parameters and attach FP32 LoRA adapters without INT4 dequantization overhead."""
    for p in model.parameters():
        p.requires_grad_(False)

    layers_adapted = 0

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        nonlocal layers_adapted
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if any(s in full_name for s in skip_names):
                    continue
                setattr(parent, name, FP32LoRALinear(child, rank=rank, alpha=alpha))
                layers_adapted += 1
            else:
                _recurse(child, full_name)

    _recurse(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "qlora_backend": "fp32_lora",
        "rank": int(rank),
        "alpha": float(alpha),
        "layers_adapted": layers_adapted,
        "trainable_parameters": trainable,
        "frozen_parameters": total_params - trainable,
    }


def merge_fp32_lora(model: nn.Module) -> int:
    """Fold all FP32LoRALinear adapters back into standard nn.Linear layers for zero runtime overhead."""
    merged_count = 0

    def _recurse(parent: nn.Module) -> None:
        nonlocal merged_count
        for name, child in list(parent.named_children()):
            if isinstance(child, FP32LoRALinear):
                setattr(parent, name, child.to_merged_linear())
                merged_count += 1
            else:
                _recurse(child)

    _recurse(model)
    return merged_count


@torch.inference_mode()
def benchmark_int4_vs_fp32(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    group_size: int = 32,
    min_cosine_similarity: float = 0.97,
) -> Dict[str, Any]:
    """Compare fp32 and int4 logits, latency, throughput, and quality gate (#525)."""
    model.eval()
    q_model = copy.deepcopy(model)
    q_summary = quantize_aix_model_int4(q_model, group_size=group_size)

    t0 = time.perf_counter()
    fp_out = model(input_ids)
    fp_ms = (time.perf_counter() - t0) * 1000.0
    fp_logits = fp_out["logits"] if isinstance(fp_out, dict) else fp_out

    t1 = time.perf_counter()
    q_out = q_model(input_ids)
    q_ms = (time.perf_counter() - t1) * 1000.0
    q_logits = q_out["logits"] if isinstance(q_out, dict) else q_out

    cos = float(F.cosine_similarity(fp_logits.flatten(), q_logits.flatten(), dim=0).item())
    max_diff = float((fp_logits - q_logits).abs().max().item())
    n_tok = int(input_ids.numel())
    accepted = cos >= float(min_cosine_similarity)
    return {
        "capabilities": check_quantization_capabilities(str(input_ids.device.type)),
        "quantization": q_summary,
        "cosine_similarity": round(cos, 6),
        "max_abs_logit_diff": round(max_diff, 6),
        "min_cosine_similarity": float(min_cosine_similarity),
        "accepted": accepted,
        "rejection_reason": None if accepted else f"cosine_similarity {cos:.6f} < {min_cosine_similarity}",
        "fp32_latency_ms": round(fp_ms, 3),
        "int4_latency_ms": round(q_ms, 3),
        "fp32_tok_per_sec": round(n_tok / max(1e-6, fp_ms / 1000.0), 2),
        "int4_tok_per_sec": round(n_tok / max(1e-6, q_ms / 1000.0), 2),
    }


def load_safetensors_as_int4(
    model: nn.Module,
    ckpt_path: Path,
    *,
    group_size: int = 32,
    skip_names: Sequence[str] = ("lm_head",),
) -> Dict[str, Any]:
    """Stream tensors from `.safetensors` via mmap and quantize Linear layers on the fly (#542)."""
    from safetensors import safe_open

    path = Path(ckpt_path)
    fp32_bytes = 0
    int4_bytes = 0
    layers_quantized = 0
    layers_skipped = 0
    tensors_loaded = 0

    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())

        # Load non-linear parameters/buffers first (embeddings, norms, etc.)
        linear_prefixes = set()
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                linear_prefixes.add(name)

        for k in sorted(keys):
            if k.endswith(".weight") or k.endswith(".bias"):
                mod_name = k.rsplit(".", 1)[0]
                if mod_name in linear_prefixes:
                    continue
            target_param = model
            parts = k.split(".")
            for p in parts[:-1]:
                target_param = getattr(target_param, p)
            attr = getattr(target_param, parts[-1])
            with torch.no_grad():
                attr.copy_(f.get_tensor(k))
            tensors_loaded += 1

        # Stream each Linear weight+bias one at a time and quantize immediately
        def _recurse(parent: nn.Module, prefix: str = "") -> None:
            nonlocal fp32_bytes, int4_bytes, layers_quantized, layers_skipped, tensors_loaded
            for name, child in list(parent.named_children()):
                full_name = f"{prefix}.{name}" if prefix else name
                if isinstance(child, nn.Linear):
                    w_key = f"{full_name}.weight"
                    b_key = f"{full_name}.bias"
                    w = f.get_tensor(w_key) if w_key in keys else child.weight.detach()
                    b = f.get_tensor(b_key) if b_key in keys else child.bias
                    tensors_loaded += (1 if w_key in keys else 0) + (1 if b_key in keys else 0)
                    w_bytes = w.numel() * 4
                    b_bytes = (b.numel() * 4) if b is not None else 0
                    if any(s in full_name for s in skip_names):
                        with torch.no_grad():
                            child.weight.copy_(w)
                            if b is not None and child.bias is not None:
                                child.bias.copy_(b)
                        fp32_bytes += w_bytes + b_bytes
                        int4_bytes += w_bytes + b_bytes
                        layers_skipped += 1
                    else:
                        tmp_lin = nn.Linear(child.in_features, child.out_features, bias=(b is not None))
                        with torch.no_grad():
                            tmp_lin.weight.copy_(w)
                            if b is not None and tmp_lin.bias is not None:
                                tmp_lin.bias.copy_(b)
                        q_child = QuantizedInt4Linear.from_linear(tmp_lin, group_size=group_size)
                        setattr(parent, name, q_child)
                        fp32_bytes += w_bytes + b_bytes
                        int4_bytes += (
                            q_child.packed_weight.numel()
                            + q_child.scales.numel() * 2
                            + b_bytes
                        )
                        layers_quantized += 1
                    del w, b
                else:
                    _recurse(child, full_name)

        _recurse(model)

    model.eval()
    return {
        "checkpoint_path": str(path),
        "tensors_streamed": tensors_loaded,
        "layers_quantized": layers_quantized,
        "layers_skipped": layers_skipped,
        "fp32_linear_bytes": fp32_bytes,
        "int4_linear_bytes": int4_bytes,
        "compression_ratio": round(fp32_bytes / max(1, int4_bytes), 2),
    }


def extract_int4_lora_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only trainable LoRA A/B matrices from a QuantizedInt4LoRALinear model (#611)."""
    state: Dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, QuantizedInt4LoRALinear):
            state[f"{name}.lora_A"] = mod.lora_A.detach().cpu().clone()
            state[f"{name}.lora_B"] = mod.lora_B.detach().cpu().clone()
    return state


def load_int4_lora_state(
    model: nn.Module,
    lora_state: Dict[str, torch.Tensor],
    *,
    zero_missing: bool = True,
) -> Dict[str, Any]:
    """Hot-swap LoRA A/B matrices onto a resident int4-LoRA model without touching base weights (#611)."""
    loaded = 0
    zeroed = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not isinstance(mod, QuantizedInt4LoRALinear):
                continue
            k_a = f"{name}.lora_A"
            k_b = f"{name}.lora_B"
            if k_a in lora_state and k_b in lora_state:
                mod.lora_A.copy_(lora_state[k_a].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(lora_state[k_b].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                loaded += 1
            elif zero_missing:
                mod.lora_B.zero_()
                zeroed += 1
    return {"layers_loaded": loaded, "layers_zeroed": zeroed}


def compact_int4_lora_state(
    lora_state: Dict[str, torch.Tensor],
    *,
    eps: float = 1e-7,
) -> Dict[str, torch.Tensor]:
    """Strip near-zero `(lora_A, lora_B)` adapter pairs to shrink cartridge size (#647)."""
    compacted: Dict[str, torch.Tensor] = {}
    thresh = float(eps)
    for k_b, v_b in lora_state.items():
        if not k_b.endswith(".lora_B"):
            continue
        prefix = k_b[: -len(".lora_B")]
        k_a = f"{prefix}.lora_A"
        if float(v_b.detach().abs().max().item()) > thresh and k_a in lora_state:
            compacted[k_a] = lora_state[k_a]
            compacted[k_b] = v_b
    return compacted


def freeze_base_for_lora(model: nn.Module) -> Dict[str, int]:
    """Freeze all non-LoRA parameters and clear their gradients to save optimizer RAM (#657)."""
    trainable = 0
    frozen = 0
    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            p.requires_grad_(True)
            trainable += p.numel()
        else:
            p.requires_grad_(False)
            p.grad = None
            frozen += p.numel()
    return {"trainable_params": trainable, "frozen_params": frozen}


def model_memory_footprint_mb(model: nn.Module) -> Dict[str, float]:
    """Return exact parameter & buffer memory footprint breakdown in MiB (#657)."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    trainable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    mib = 1024.0 * 1024.0
    return {
        "parameters_mb": round(param_bytes / mib, 4),
        "buffers_mb": round(buffer_bytes / mib, 4),
        "trainable_mb": round(trainable_bytes / mib, 4),
        "total_mb": round((param_bytes + buffer_bytes) / mib, 4),
    }


def save_model_fp16(model: nn.Module, path: Path) -> Path:
    """Export floating-point model weights as float16 safetensors (2x smaller disk footprint, #667)."""
    from safetensors.torch import save_file

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        k: (
            (v.detach().cpu().to(torch.float16) if v.detach().cpu().to(torch.float16).is_contiguous() else v.detach().cpu().to(torch.float16).contiguous())
            if v.is_floating_point()
            else (v.detach().cpu() if v.detach().cpu().is_contiguous() else v.detach().cpu().contiguous())
        )
        for k, v in model.state_dict().items()
    }
    save_file(state, str(out_path))
    return out_path


def cast_model_fp16(model: nn.Module) -> int:
    """Cast all floating-point parameters and buffers in `model` to float16 (#676)."""
    converted = 0
    for p in model.parameters():
        if p.is_floating_point() and p.dtype != torch.float16:
            p.data = p.data.to(torch.float16)
            converted += 1
    for b in model.buffers():
        if b.is_floating_point() and b.dtype != torch.float16:
            b.data = b.data.to(torch.float16)
            converted += 1
    return converted


def release_int4_runtime_memory(model: nn.Module) -> int:
    """Clear cached dequantized weight tensors and run GC to reclaim RAM (#697)."""
    import gc

    cleared = set_int4_weight_cache(model, False)
    gc.collect()
    return cleared


def quantize_module_tree_int4_streaming(model: nn.Module, *, group_size: int = 32) -> Dict[str, Any]:
    """Quantize `nn.Linear` layers to `QuantizedInt4Linear` one-by-one with immediate weight GC (#718)."""
    import gc

    replaced = 0
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and not isinstance(child, (QuantizedInt4Linear, QuantizedInt4LoRALinear)):
                if child_name == "lm_head" or child.in_features < 16 or child.out_features < 16:
                    continue
                q_mod = QuantizedInt4Linear.from_linear(child, group_size=int(group_size))
                setattr(parent, child_name, q_mod)
                del child
                replaced += 1
    gc.collect()
    return {"layers_quantized": replaced, "group_size": int(group_size)}


def build_int4_model_from_config(cfg: Any, *, group_size: int = 32) -> Dict[str, Any]:
    """Construct an `AIXZeroModel` and stream-quantize it to int4 immediately (#726)."""
    from aix_zero.architecture import AIXZeroModel

    model = AIXZeroModel(cfg)
    rep = quantize_module_tree_int4_streaming(model, group_size=int(group_size))
    fp = model_memory_footprint_mb(model)
    return {"model": model, "quantization": rep, "footprint_mb": fp}


def estimate_int4_ram_mb(model: nn.Module) -> Dict[str, float]:
    """Report actual int4+buffer RAM vs fp32 equivalent RAM in MiB (#737)."""
    fp = model_memory_footprint_mb(model)
    n_int4_layers = sum(1 for m in model.modules() if isinstance(m, QuantizedInt4Linear))
    packed_bytes = sum(
        m.packed_weight.numel() + m.scales.numel() * m.scales.element_size()
        for m in model.modules()
        if isinstance(m, QuantizedInt4Linear)
    )
    fp32_equiv_bytes = sum(
        m.in_features * m.out_features * 4
        for m in model.modules()
        if isinstance(m, QuantizedInt4Linear)
    )
    mib = 1024.0 * 1024.0
    return {
        "int4_layers": float(n_int4_layers),
        "int4_weights_mb": round(packed_bytes / mib, 4),
        "fp32_equiv_mb": round(fp32_equiv_bytes / mib, 4),
        "total_model_mb": fp["total_mb"],
    }


def estimate_moe_active_ram_mb(model: nn.Module) -> Dict[str, float]:
    """Report active vs total int4 MoE RAM footprint in MiB (#771)."""
    base = estimate_int4_ram_mb(model)
    cfg = getattr(model, "config", None)
    n_experts = max(1, int(getattr(cfg, "n_moe_experts", 1) or 1))
    top_k = max(1, min(n_experts, int(getattr(cfg, "moe_top_k", 1) or 1)))
    active_ratio = float(top_k) / float(n_experts)
    return {
        **base,
        "moe_experts": float(n_experts),
        "moe_top_k": float(top_k),
        "active_ram_ratio": round(active_ratio, 4),
        "active_int4_weights_mb": round(base["int4_weights_mb"] * active_ratio, 4),
    }


def checkpoint_disk_savings_mb(model: nn.Module) -> Dict[str, float]:
    """Compare FP32 vs FP16 vs INT4 checkpoint disk footprint in MiB (#781)."""
    base = estimate_int4_ram_mb(model)
    fp32_mb = max(base["fp32_equiv_mb"], 1e-6)
    fp16_mb = round(fp32_mb * 0.5, 4)
    int4_mb = base["int4_weights_mb"]
    return {
        "fp32_mb": fp32_mb,
        "fp16_mb": fp16_mb,
        "int4_mb": int4_mb,
        "int4_vs_fp32_ratio": round(fp32_mb / max(int4_mb, 1e-6), 2),
    }


class BinLoRAAdapterBank:
    """In-memory / safetensors bank of hot-swappable per-domain int4-LoRA adapters (#611, #620, #630)."""

    def __init__(self, *, max_cached_bins: Optional[int] = None) -> None:
        self._bins: Dict[str, Dict[str, torch.Tensor]] = {}
        self._bin_paths: Dict[str, Path] = {}
        self._lru_order: List[str] = []
        self.max_cached_bins: Optional[int] = int(max_cached_bins) if max_cached_bins is not None else None

    def _touch_lru(self, key: str) -> None:
        if key in self._lru_order:
            self._lru_order.remove(key)
        self._lru_order.append(key)
        if self.max_cached_bins is not None and self.max_cached_bins > 0:
            while len(self._bins) > self.max_cached_bins and self._lru_order:
                oldest = self._lru_order.pop(0)
                if oldest != key and oldest in self._bins and oldest in self._bin_paths:
                    del self._bins[oldest]

    @staticmethod
    def _resolve_storage_dtype(dtype: str) -> torch.dtype:
        norm = str(dtype).strip().lower()
        if norm in {"fp16", "float16", "half"}:
            return torch.float16
        if norm in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if norm in {"fp32", "float32", "full"}:
            return torch.float32
        raise ValueError(f"Unsupported adapter storage dtype: {dtype!r}")

    def register_bin(
        self,
        bin_name: str,
        lora_state: Dict[str, torch.Tensor],
        *,
        dtype: str = "fp16",
    ) -> int:
        target_dtype = self._resolve_storage_dtype(dtype)
        copied = {
            k: v.detach().cpu().to(dtype=target_dtype if v.is_floating_point() else v.dtype).clone()
            for k, v in lora_state.items()
        }
        key = str(bin_name)
        self._bins[key] = copied
        self._touch_lru(key)
        return sum(t.numel() * t.element_size() for t in copied.values())

    def save_bin(self, bin_name: str, path: Path, *, dtype: Optional[str] = None) -> Path:
        from safetensors.torch import save_file
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        key = str(bin_name)
        tensors = self._bins[key]
        if dtype is not None:
            target_dtype = self._resolve_storage_dtype(dtype)
            tensors = {
                k: v.to(dtype=target_dtype) if v.is_floating_point() else v
                for k, v in tensors.items()
            }
        save_file(tensors, str(out_path))
        self._bin_paths[key] = out_path
        return out_path

    def load_bin(self, bin_name: str, path: Path, *, dtype: str = "fp16", lazy: bool = False) -> int:
        from safetensors.torch import load_file
        key = str(bin_name)
        p = Path(path)
        self._bin_paths[key] = p
        if lazy:
            return p.stat().st_size if p.exists() else 0
        state = load_file(str(p))
        return self.register_bin(key, state, dtype=dtype)

    def activate_bin(self, model: nn.Module, bin_name: Optional[str]) -> Dict[str, Any]:
        key = str(bin_name) if bin_name is not None else None
        if key is not None and key not in self._bins and key in self._bin_paths:
            self.load_bin(key, self._bin_paths[key], lazy=False)
        if key is None or key not in self._bins:
            res = load_int4_lora_state(model, {}, zero_missing=True)
            res["active_bin"] = None
            return res
        self._touch_lru(key)
        res = load_int4_lora_state(model, self._bins[key], zero_missing=True)
        res["active_bin"] = key
        return res

    def list_bins(self) -> List[str]:
        return sorted(set(self._bins.keys()) | set(self._bin_paths.keys()))

    def cached_bins(self) -> List[str]:
        return sorted(self._bins.keys())


def estimate_lora_bank_mb(bank: BinLoRAAdapterBank) -> Dict[str, float]:
    """Report total in-memory MiB across cached LoRA bins in a BinLoRAAdapterBank (#791)."""
    total_bytes = 0
    for name in bank.cached_bins():
        state = bank._bins.get(name, {})
        for t in state.values():
            if isinstance(t, torch.Tensor):
                total_bytes += t.numel() * t.element_size()
    return {
        "cached_bins": float(len(bank.cached_bins())),
        "total_bins": float(len(bank.list_bins())),
        "cached_ram_mb": round(total_bytes / (1024.0 * 1024.0), 4),
    }


def estimate_total_system_ram_mb(
    model: nn.Module,
    *,
    bank: Optional[BinLoRAAdapterBank] = None,
    retriever: Optional[Any] = None,
) -> Dict[str, float]:
    """Unified RAM/disk resource footprint across INT4 model, LoRA bank, and SQLite shards (#801)."""
    m_fp = estimate_int4_ram_mb(model)
    b_mb = estimate_lora_bank_mb(bank)["cached_ram_mb"] if bank is not None else 0.0
    s_mb = retriever.estimate_sqlite_shard_disk_mb()["total_disk_mb"] if retriever is not None else 0.0
    return {
        "model_mb": m_fp["total_model_mb"],
        "lora_bank_mb": b_mb,
        "sqlite_shards_mb": s_mb,
        "combined_mb": round(m_fp["total_model_mb"] + b_mb + s_mb, 4),
    }


def estimate_peak_training_ram_mb(
    cfg: Any,
    *,
    batch_size: int = 4,
    seq_len: int = 128,
) -> Dict[str, float]:
    """Estimate model + AdamW optimizer + activation RAM in MiB before launching training (#810)."""
    d_model = int(getattr(cfg, "d_model", 64))
    d_ff = int(getattr(cfg, "d_ff", d_model * 4))
    n_layers = int(getattr(cfg, "n_encoder_layers", 1)) + int(getattr(cfg, "n_decoder_layers", 1)) + 1
    vocab_size = int(getattr(cfg, "vocab_size", 256))
    approx_params = vocab_size * d_model * 2 + n_layers * (4 * d_model * d_model + 3 * d_model * d_ff)
    mib = 1024.0 * 1024.0
    weights_mb = (approx_params * 4.0) / mib
    adamw_mb = (approx_params * 12.0) / mib
    acts_mb = (int(batch_size) * int(seq_len) * d_model * n_layers * 16.0) / mib
    return {
        "weights_mb": round(weights_mb, 3),
        "adamw_mb": round(adamw_mb, 3),
        "activations_mb": round(acts_mb, 3),
        "estimated_peak_mb": round(weights_mb + adamw_mb + acts_mb, 3),
    }


def estimate_lora_merge_savings_mb(bank: BinLoRAAdapterBank) -> Dict[str, float]:
    """Report RAM saved when folding a LoRA adapter vs holding separate cached bins (#851)."""
    rep = estimate_lora_bank_mb(bank)
    return {
        "separate_bins_mb": rep["cached_ram_mb"],
        "merged_overhead_mb": 0.0,
        "saved_mb": rep["cached_ram_mb"],
    }


class BitLinear158(nn.Module):
    """BitNet b1.58 ternary {-1, 0, +1} absmean STE Linear layer for CPU/edge efficiency."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        gamma = w.abs().mean().clamp_min(1e-5)
        w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0) * gamma
        w_ste = w + (w_q - w).detach()
        x_scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
        x_q = torch.clamp(torch.round(x * x_scale), -128.0, 127.0) / x_scale
        x_ste = x + (x_q - x).detach()
        return F.linear(x_ste, w_ste, self.bias)


def convert_to_bitnet158(
    model: nn.Module,
    *,
    exclude: Tuple[str, ...] = ("lm_head", "token_emb"),
) -> int:
    """Replace eligible nn.Linear layers with BitLinear158 in-place, returning count."""
    replaced = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or isinstance(mod, BitLinear158):
            continue
        if any(ex in name for ex in exclude):
            continue
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        bl = BitLinear158(mod.in_features, mod.out_features, bias=(mod.bias is not None)).to(mod.weight.device)
        with torch.no_grad():
            bl.weight.copy_(mod.weight)
            if mod.bias is not None and bl.bias is not None:
                bl.bias.copy_(mod.bias)
        setattr(parent, parts[-1], bl)
        replaced += 1
    return replaced


def hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    """Fast orthonormal Walsh-Hadamard transform along the last dimension (power-of-2 padded)."""
    orig_d = x.shape[-1]
    pad_d = 1 << (orig_d - 1).bit_length()
    h = F.pad(x, (0, pad_d - orig_d)) if pad_d != orig_d else x
    cur = h.reshape(-1, pad_d)
    step = 1
    while step < pad_d:
        cur = cur.view(-1, pad_d // (2 * step), 2, step)
        a = cur[:, :, 0, :]
        b = cur[:, :, 1, :]
        cur = torch.cat([a + b, a - b], dim=-1)
        step *= 2
    out = cur.reshape(*h.shape[:-1], pad_d) * (pad_d ** -0.5)
    return out[..., :orig_d] if pad_d != orig_d else out


class QuaRotBitLinear158(nn.Module):
    """QuaRot Hadamard-rotated BitNet 1.58-bit layer to smooth outlier channels before quantization."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.inner = BitLinear158(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = hadamard_transform(x)
        w_rot = hadamard_transform(self.inner.weight)
        gamma = w_rot.abs().mean().clamp_min(1e-5)
        w_q = torch.clamp(torch.round(w_rot / gamma), -1.0, 1.0) * gamma
        w_ste = w_rot + (w_q - w_rot).detach()
        x_scale = 127.0 / x_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
        x_q = torch.clamp(torch.round(x_rot * x_scale), -128.0, 127.0) / x_scale
        x_ste = x_rot + (x_q - x_rot).detach()
        return F.linear(x_ste, w_ste, self.inner.bias)
