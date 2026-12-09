"""Disk-backed LRU MoE expert streaming for out-of-core 1T-scale sparse models.

Allows `MixtureOfReasoningExperts` to keep only `max_cached_experts` active
experts in RAM while storing the full expert bank on disk as individual
`.safetensors` shards.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from aix_zero.architecture import AIXZeroConfig, MixtureOfReasoningExperts, SwiGLUFFN


class DiskBackedExpertStreamer:
    """Bounded-LRU disk-backed expert loader + sparse router runner."""

    def __init__(
        self,
        shard_dir: Path,
        config: AIXZeroConfig,
        *,
        max_cached_experts: int = 4,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.config = config
        self.max_cached_experts = max(1, int(max_cached_experts))
        self.expert_ff = max(64, config.d_ff // 2)
        self._cache: "OrderedDict[int, SwiGLUFFN]" = OrderedDict()

    @classmethod
    def from_moe(
        cls,
        moe: MixtureOfReasoningExperts,
        config: AIXZeroConfig,
        shard_dir: Path,
        *,
        max_cached_experts: int = 4,
        dtype: str = "fp16",
        quantize_int4: bool = False,
    ) -> "DiskBackedExpertStreamer":
        import copy
        from aix_zero.int4_quantization import quantize_module_tree_int4_streaming

        out_dir = Path(shard_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        use_fp16 = str(dtype).lower() in ("fp16", "float16")
        for idx, exp in enumerate(moe.experts):
            target_mod = exp
            if quantize_int4:
                target_mod = copy.deepcopy(exp)
                quantize_module_tree_int4_streaming(target_mod, group_size=32)
            state = {
                k: (
                    v.detach().cpu().to(torch.float16).contiguous()
                    if (not quantize_int4 and use_fp16 and v.is_floating_point())
                    else v.detach().cpu().contiguous()
                )
                for k, v in target_mod.state_dict().items()
            }
            save_file(state, str(out_dir / f"expert_{idx:04d}.safetensors"))
        inst = cls(out_dir, config, max_cached_experts=max_cached_experts)
        inst.quantize_int4 = bool(quantize_int4)
        return inst

    def get_expert(self, expert_idx: int) -> SwiGLUFFN:
        idx = int(expert_idx)
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        shard_path = self.shard_dir / f"expert_{idx:04d}.safetensors"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing expert shard: {shard_path}")
        exp = SwiGLUFFN(self.config, d_ff_override=self.expert_ff)
        raw_state = load_file(str(shard_path))
        if getattr(self, "quantize_int4", False) or any(k.endswith(".packed_weight") for k in raw_state):
            from aix_zero.int4_quantization import quantize_module_tree_int4_streaming
            quantize_module_tree_int4_streaming(exp, group_size=32)
            exp.load_state_dict(raw_state, strict=True)
        else:
            loaded = {
                k: v.to(torch.float32) if v.is_floating_point() else v
                for k, v in raw_state.items()
            }
            exp.load_state_dict(loaded, strict=True)
        exp.eval()
        self._cache[idx] = exp
        while len(self._cache) > self.max_cached_experts:
            self._cache.popitem(last=False)
        return exp

    def cached_expert_ids(self) -> List[int]:
        return list(self._cache.keys())

    @torch.inference_mode()
    def forward_moe(
        self,
        moe: MixtureOfReasoningExperts,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute sparse top-k routing using disk-streamed experts."""
        router_logits = moe.router(x)
        router_probs = F.softmax(router_logits, dim=-1)
        top_vals, top_idx = torch.topk(router_probs, k=moe.top_k, dim=-1)
        top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-8)

        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        idx_flat = top_idx.reshape(-1, moe.top_k)
        val_flat = top_vals.reshape(-1, moe.top_k)
        routed_flat = torch.zeros_like(x_flat)

        unique_experts = torch.unique(idx_flat).tolist()
        for e_idx in unique_experts:
            mask = idx_flat == int(e_idx)
            tok_pos, k_pos = torch.where(mask)
            if tok_pos.numel() == 0:
                continue
            exp_mod = self.get_expert(int(e_idx))
            exp_out = exp_mod(x_flat.index_select(0, tok_pos))
            weights = val_flat[tok_pos, k_pos].unsqueeze(-1)
            routed_flat.index_add_(0, tok_pos, exp_out * weights)

        routed = routed_flat.reshape(B, T, D)
        combined = moe.shared_expert(x) + 0.5 * routed if moe.use_shared_expert else routed
        return combined, x.new_zeros(())
