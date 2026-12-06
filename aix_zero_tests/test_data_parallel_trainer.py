"""Unit tests for DataParallelCPUTrainer & recurrent-depth warmup curriculum (#589)."""

from __future__ import annotations

import copy
import unittest

import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.data_parallel_trainer import (
    DataParallelCPUTrainer,
    compute_recurrent_warmup_steps,
)


class DataParallelTrainerTests(unittest.TestCase):
    def test_compute_recurrent_warmup_steps_schedule(self) -> None:
        self.assertEqual(compute_recurrent_warmup_steps(0, 100, 3, enabled=True), 1)
        self.assertEqual(compute_recurrent_warmup_steps(19, 100, 3, enabled=True), 1)
        self.assertEqual(compute_recurrent_warmup_steps(20, 100, 3, enabled=True), 2)
        self.assertEqual(compute_recurrent_warmup_steps(44, 100, 3, enabled=True), 2)
        self.assertEqual(compute_recurrent_warmup_steps(45, 100, 3, enabled=True), 3)
        self.assertEqual(compute_recurrent_warmup_steps(0, 100, 3, enabled=False), 3)

    def test_active_recurrent_steps_forward_backward(self) -> None:
        torch.manual_seed(0)
        cfg = AIXZeroConfig(
            vocab_size=64,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            n_encoder_layers=1,
            n_recurrent_steps=3,
            n_decoder_layers=1,
            max_seq_len=32,
            use_moe=False,
            use_vocab_copy_head=True,
        )
        m = AIXZeroModel(cfg)
        m.set_expert_dispatch("sparse")
        x = torch.randint(1, 64, (4, 16))
        for rec in (1, 2, 3):
            m.zero_grad(set_to_none=True)
            out = m(x, labels=x, active_recurrent_steps=rec)
            self.assertTrue(torch.isfinite(out["loss"]).item())
            out["loss"].backward()
            self.assertIsNotNone(m.token_emb.weight.grad)

    def test_two_worker_dp_matches_single_worker_update(self) -> None:
        torch.manual_seed(7)
        cfg = AIXZeroConfig(
            vocab_size=48,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            n_encoder_layers=1,
            n_recurrent_steps=2,
            n_decoder_layers=1,
            max_seq_len=32,
            use_moe=False,
            use_vocab_copy_head=True,
        )
        m1 = AIXZeroModel(cfg)
        m1.set_expert_dispatch("sparse")
        m2 = copy.deepcopy(m1)

        x = torch.randint(1, 48, (8, 14))
        w = torch.ones((8, 14), dtype=torch.float32)

        with DataParallelCPUTrainer(
            m1, cfg, dispatch_mode="sparse", num_workers=1, threads_per_worker=1, lr=1e-3
        ) as dp1:
            loss1 = dp1.step([(x, x, w)], active_recurrent_steps=1)

        with DataParallelCPUTrainer(
            m2, cfg, dispatch_mode="sparse", num_workers=2, threads_per_worker=1, lr=1e-3
        ) as dp2:
            loss2 = dp2.step([(x, x, w)], active_recurrent_steps=1)

        self.assertAlmostEqual(loss1, loss2, places=4)
        max_param_diff = max(
            (p1 - p2).abs().max().item()
            for p1, p2 in zip(m1.parameters(), m2.parameters())
        )
        self.assertLess(max_param_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
