"""Native group-wise int4 weight-only quantization for AIXZeroModel inference (#522).

Packs symmetric signed 4-bit weights (range [-7, 7]) two nibbles per `uint8` byte
with per-group `float16` scales, cutting `nn.Linear` weight memory by ~5-7x.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def dequantize_weight(self) -> torch.Tensor:
        low = (self.packed_weight & 0x0F).to(torch.int16) - 8
        high = ((self.packed_weight >> 4) & 0x0F).to(torch.int16) - 8
        unpacked = torch.stack([low, high], dim=-1).view(self.out_features, self.n_groups, self.group_size)
        w = unpacked.to(torch.float32) * self.scales.to(torch.float32).unsqueeze(-1)
        return w.view(self.out_features, self.padded_in)[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight().to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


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
