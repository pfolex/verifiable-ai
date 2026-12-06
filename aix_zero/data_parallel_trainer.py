"""Synchronous CPU Data-Parallel Trainer using shared-memory gradient allreduce (#589).

Eliminates per-step pickling overhead by allocating a single shared-memory
gradient buffer across `num_workers` forked worker processes, each pinned to
`threads_per_worker` intra-op CPU threads. Every worker holds an identical
model + AdamW replica and applies the exact averaged gradient vector, so no
parameter broadcast is needed after initialization.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.multiprocessing as mp
import torch.nn as nn


def compute_recurrent_warmup_steps(
    step_idx: int,
    total_steps: int,
    max_steps: int,
    *,
    enabled: bool = True,
) -> int:
    """Progressive recurrent-depth schedule: 1 -> 2 -> max_steps (#589)."""
    m = max(1, int(max_steps))
    if not enabled or m <= 1 or int(total_steps) <= 0:
        return m
    frac = float(step_idx) / float(max(1, int(total_steps)))
    if frac < 0.20:
        return 1
    if frac < 0.45 and m >= 2:
        return 2
    return m


def _flatten_grads(params: Sequence[nn.Parameter], out_buf: torch.Tensor) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        if p.grad is not None:
            out_buf[offset : offset + n].copy_(p.grad.detach().reshape(-1))
        else:
            out_buf[offset : offset + n].zero_()
        offset += n


def _assign_grads(params: Sequence[nn.Parameter], in_buf: torch.Tensor) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        if p.grad is None:
            p.grad = in_buf[offset : offset + n].view_as(p).clone()
        else:
            p.grad.copy_(in_buf[offset : offset + n].view_as(p))
        offset += n


def _dp_worker_loop(
    rank: int,
    threads_per_worker: int,
    model_config,
    dispatch_mode: str,
    init_state: Dict[str, torch.Tensor],
    lr: float,
    weight_decay: float,
    grad_clip: float,
    shared_grad_buf: torch.Tensor,
    shared_mean_grad: torch.Tensor,
    shared_loss_buf: torch.Tensor,
    pipe_conn,
    grad_ready_ev,
    step_go_ev,
) -> None:
    from aix_zero.architecture import AIXZeroModel

    torch.set_num_threads(max(1, int(threads_per_worker)))
    model = AIXZeroModel(model_config)
    model.set_expert_dispatch(dispatch_mode)
    model.load_state_dict(init_state)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))

    while True:
        msg = pipe_conn.recv()
        cmd = msg[0]
        if cmd == "STOP":
            break
        if cmd == "GET_STATE":
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            pipe_conn.send(state)
            continue
        if cmd == "STEP":
            _, micro_batches, step_lr, active_rec = msg
            for pg in opt.param_groups:
                pg["lr"] = float(step_lr)
            opt.zero_grad(set_to_none=True)
            accum = max(1, len(micro_batches))
            local_loss = 0.0
            for xb, yb, wb in micro_batches:
                if xb is None or xb.numel() == 0:
                    continue
                out = model(
                    xb,
                    labels=yb,
                    token_weights=wb,
                    active_recurrent_steps=active_rec,
                )
                loss = out["loss"] / float(accum)
                loss.backward()
                local_loss += float(loss.detach().item())

            _flatten_grads(params, shared_grad_buf[rank])
            shared_loss_buf[rank] = float(local_loss)
            grad_ready_ev.set()
            step_go_ev.wait()
            step_go_ev.clear()

            _assign_grads(params, shared_mean_grad)
            if float(grad_clip) > 0.0:
                torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
            opt.step()


class DataParallelCPUTrainer:
    """Persistent multi-worker synchronous CPU data-parallel trainer (#589)."""

    def __init__(
        self,
        model: nn.Module,
        model_config=None,
        *,
        dispatch_mode: str = "sparse",
        num_workers: int = 1,
        threads_per_worker: int = 2,
        lr: float = 2.5e-3,
        weight_decay: float = 0.01,
        grad_clip: float = 1.0,
    ) -> None:
        self.model = model
        self.model_config = model_config if model_config is not None else getattr(model, "config", None)
        self.dispatch_mode = str(dispatch_mode)
        self.num_workers = max(1, int(num_workers))
        self.threads_per_worker = max(1, int(threads_per_worker))
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)

        self._procs: List[Any] = []
        self._parent_conns: List[Any] = []
        self._grad_ready_evs: List[Any] = []
        self._step_go_evs: List[Any] = []
        self._shared_grad_buf: Optional[torch.Tensor] = None
        self._shared_mean_grad: Optional[torch.Tensor] = None
        self._shared_loss_buf: Optional[torch.Tensor] = None
        self._opt: Optional[torch.optim.Optimizer] = None
        self._params: List[nn.Parameter] = [p for p in model.parameters() if p.requires_grad]

    def start(self) -> None:
        if self.num_workers <= 1:
            self._opt = torch.optim.AdamW(
                self._params, lr=self.lr, weight_decay=self.weight_decay
            )
            return

        ctx = mp.get_context("spawn")
        total_params = sum(p.numel() for p in self._params)
        self._shared_grad_buf = torch.zeros(
            (self.num_workers, total_params), dtype=torch.float32
        ).share_memory_()
        self._shared_mean_grad = torch.zeros(
            (total_params,), dtype=torch.float32
        ).share_memory_()
        self._shared_loss_buf = torch.zeros(
            (self.num_workers,), dtype=torch.float32
        ).share_memory_()

        init_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        for rank in range(self.num_workers):
            p_conn, c_conn = ctx.Pipe()
            g_ev = ctx.Event()
            s_ev = ctx.Event()
            proc = ctx.Process(
                target=_dp_worker_loop,
                args=(
                    rank,
                    self.threads_per_worker,
                    self.model_config,
                    self.dispatch_mode,
                    init_state,
                    self.lr,
                    self.weight_decay,
                    self.grad_clip,
                    self._shared_grad_buf,
                    self._shared_mean_grad,
                    self._shared_loss_buf,
                    c_conn,
                    g_ev,
                    s_ev,
                ),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            self._procs.append(proc)
            self._parent_conns.append(p_conn)
            self._grad_ready_evs.append(g_ev)
            self._step_go_evs.append(s_ev)

    def step(
        self,
        micro_batches: Sequence[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
        *,
        lr: Optional[float] = None,
        active_recurrent_steps: Optional[int] = None,
    ) -> float:
        step_lr = self.lr if lr is None else float(lr)
        if self.num_workers <= 1:
            assert self._opt is not None
            self.model.train()
            for pg in self._opt.param_groups:
                pg["lr"] = step_lr
            self._opt.zero_grad(set_to_none=True)
            accum = max(1, len(micro_batches))
            total_loss = 0.0
            for xb, yb, wb in micro_batches:
                out = self.model(
                    xb,
                    labels=yb,
                    token_weights=wb,
                    active_recurrent_steps=active_recurrent_steps,
                )
                loss = out["loss"] / float(accum)
                loss.backward()
                total_loss += float(loss.detach().item())
            if self.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(self._params, self.grad_clip)
            self._opt.step()
            return total_loss

        # Shard each micro-batch across workers along batch dimension
        worker_mbs: List[List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]] = [
            [] for _ in range(self.num_workers)
        ]
        for xb, yb, wb in micro_batches:
            b = xb.shape[0]
            # Split indices evenly across workers
            splits = torch.tensor_split(torch.arange(b), self.num_workers)
            for r, idx in enumerate(splits):
                if idx.numel() == 0:
                    continue
                wb_slice = wb[idx] if wb is not None else None
                worker_mbs[r].append((xb[idx], yb[idx], wb_slice))

        active_ranks = [r for r in range(self.num_workers) if worker_mbs[r]]
        for r in range(self.num_workers):
            self._parent_conns[r].send(("STEP", worker_mbs[r], step_lr, active_recurrent_steps))

        for r in range(self.num_workers):
            self._grad_ready_evs[r].wait()
            self._grad_ready_evs[r].clear()

        assert self._shared_grad_buf is not None and self._shared_mean_grad is not None and self._shared_loss_buf is not None
        denom = float(max(1, len(active_ranks)))
        self._shared_mean_grad.copy_(self._shared_grad_buf[active_ranks].sum(dim=0) / denom)
        mean_loss = float(self._shared_loss_buf[active_ranks].mean().item())

        for ev in self._step_go_evs:
            ev.set()
        return mean_loss

    def sync_to_model(self) -> None:
        if self.num_workers <= 1 or not self._parent_conns:
            return
        self._parent_conns[0].send(("GET_STATE",))
        state = self._parent_conns[0].recv()
        self.model.load_state_dict(state)

    def stop(self) -> None:
        for conn in self._parent_conns:
            try:
                conn.send(("STOP",))
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
        self._procs.clear()
        self._parent_conns.clear()
        self._grad_ready_evs.clear()
        self._step_go_evs.clear()

    def __enter__(self) -> "DataParallelCPUTrainer":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if exc_type is None:
                self.sync_to_model()
        finally:
            self.stop()
