"""Muon + AdamW hybrid optimizer using 5-step Newton-Schulz orthogonalization for 2D matrix weights (#900)."""

from __future__ import annotations

from typing import Dict, Iterable, List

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
