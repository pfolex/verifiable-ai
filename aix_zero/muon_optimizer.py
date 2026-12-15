"""Muon + AdamW hybrid optimizer using 5-step Newton-Schulz orthogonalization for 2D matrix weights (#900)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate orthogonalization of a 2D gradient matrix via 5 Newton-Schulz iterations."""
    assert grad.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.float()
    transposed = False
    if x.size(0) > x.size(1):
        x = x.t()
        transposed = True
    x = x / (x.norm() + 1e-7)
    for _ in range(int(steps)):
        a_mat = x @ x.t()
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.t()
    return x.to(grad.dtype)


class MuonHybridOptimizer:
    """Apply Muon to 2D attention/FFN matrices and AdamW to 1D/embedding/lm_head parameters."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr_adam: float = 1e-3,
        lr_muon: float = 0.015,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        self.lr_adam = float(lr_adam)
        self.lr_muon = float(lr_muon)
        self.muon_ratio = self.lr_muon / max(1e-8, self.lr_adam)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.ns_steps = int(ns_steps)

        muon_params: List[nn.Parameter] = []
        adam_params: List[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "embed" not in name and "lm_head" not in name and "tok" not in name:
                muon_params.append(p)
            else:
                adam_params.append(p)

        self.muon_params = muon_params
        self.adam = torch.optim.AdamW(
            adam_params if adam_params else muon_params,
            lr=self.lr_adam,
            weight_decay=self.weight_decay,
            foreach=True,
        )
        self._has_separate_adam = bool(adam_params)
        self._buf: Dict[int, torch.Tensor] = {}
        self.param_groups: List[Dict[str, float]] = [{"lr": self.lr_adam}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        if self._has_separate_adam:
            for p in self.muon_params:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        cur_adam_lr = float(self.param_groups[0]["lr"])
        for pg in self.adam.param_groups:
            pg["lr"] = cur_adam_lr
        self.adam.step()

        if not self._has_separate_adam:
            return

        cur_muon_lr = cur_adam_lr * self.muon_ratio
        for p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            buf = self._buf.get(pid)
            if buf is None:
                buf = torch.zeros_like(g)
                self._buf[pid] = buf
            buf.mul_(self.momentum).add_(g)
            g_orth = zeropower_via_newtonschulz5(g + self.momentum * buf, steps=self.ns_steps)
            scale = max(1.0, p.size(0) / max(1, p.size(1))) ** 0.5
            if self.weight_decay > 0.0:
                p.mul_(1.0 - cur_muon_lr * self.weight_decay)
            p.add_(g_orth, alpha=-cur_muon_lr * scale)


class GaLoreProjector:
    """Low-rank SVD gradient projector for memory-efficient 2D weight optimization (#641)."""

    def __init__(self, rank: int = 32, update_proj_gap: int = 50, scale: float = 0.25) -> None:
        self.rank = max(1, int(rank))
        self.update_proj_gap = max(1, int(update_proj_gap))
        self.scale = float(scale)
        self.ortho_matrix: Optional[torch.Tensor] = None
        self.step_count = 0
        self.proj_side = "left"

    @torch.no_grad()
    def project(self, grad: torch.Tensor) -> torch.Tensor:
        m, n = grad.shape
        r = min(self.rank, m, n)
        if self.ortho_matrix is None or (self.step_count % self.update_proj_gap == 0):
            u, _, vh = torch.linalg.svd(grad.float(), full_matrices=False)
            if m <= n:
                self.ortho_matrix = u[:, :r].to(grad.dtype)
                self.proj_side = "left"
            else:
                self.ortho_matrix = vh[:r, :].T.to(grad.dtype)
                self.proj_side = "right"
        self.step_count += 1
        if self.proj_side == "left":
            return self.ortho_matrix.T @ grad
        return grad @ self.ortho_matrix

    @torch.no_grad()
    def project_back(self, low_rank_grad: torch.Tensor) -> torch.Tensor:
        assert self.ortho_matrix is not None
        if self.proj_side == "left":
            return (self.ortho_matrix @ low_rank_grad) * self.scale
        return (low_rank_grad @ self.ortho_matrix.T) * self.scale


class GaLoreAdamW:
    """AdamW optimizer with GaLore low-rank state compression for large 2D weight matrices (#641)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        lr: float = 1e-3,
        rank: int = 32,
        update_proj_gap: int = 50,
        weight_decay: float = 0.01,
        schedule_free: bool = False,
        sf_beta: float = 0.9,
    ) -> None:
        self.lr = float(lr)
        self.rank = int(rank)
        self.update_proj_gap = int(update_proj_gap)
        self.weight_decay = float(weight_decay)
        self.schedule_free = bool(schedule_free)
        self.sf_beta = float(sf_beta)
        self.params = [p for p in params if p.requires_grad]
        self.param_groups: List[Dict[str, float]] = [{"lr": self.lr}]
        self._state: Dict[int, Dict[str, Any]] = {}
        self._sf_step = 0
        self._sf_z: Dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def eval(self) -> None:
        """Swap parameters to averaged Schedule-Free iterates for evaluation."""
        if not self.schedule_free or not self._sf_z:
            return
        for p in self.params:
            z = self._sf_z.get(id(p))
            if z is not None:
                p.copy_(z)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        cur_lr = float(self.param_groups[0]["lr"])
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            st = self._state.get(pid)
            use_galore = g.ndim == 2 and min(g.shape) > self.rank
            if st is None:
                st = {"step": 0, "projector": GaLoreProjector(self.rank, self.update_proj_gap) if use_galore else None}
                self._state[pid] = st
            st["step"] += 1
            proj: Optional[GaLoreProjector] = st["projector"]
            g_eff = proj.project(g) if proj is not None else g
            if "exp_avg" not in st:
                st["exp_avg"] = torch.zeros_like(g_eff)
                st["exp_avg_sq"] = torch.zeros_like(g_eff)
            m, v = st["exp_avg"], st["exp_avg_sq"]
            m.mul_(beta1).add_(g_eff, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g_eff, g_eff, value=1.0 - beta2)
            bc1 = 1.0 - beta1 ** st["step"]
            bc2 = 1.0 - beta2 ** st["step"]
            upd = (m / bc1) / ((v / bc2).sqrt() + eps)
            if proj is not None:
                upd = proj.project_back(upd)
            if self.weight_decay > 0.0:
                p.mul_(1.0 - cur_lr * self.weight_decay)
            p.add_(upd, alpha=-cur_lr)
            if self.schedule_free:
                self._sf_step += 1
                c_k = 1.0 / float(max(1, self._sf_step // max(1, len(self.params))))
                z = self._sf_z.get(pid)
                if z is None:
                    self._sf_z[pid] = p.detach().clone()
                else:
                    z.mul_(1.0 - c_k).add_(p, alpha=c_k)
                    p.lerp_(z, 1.0 - self.sf_beta)
