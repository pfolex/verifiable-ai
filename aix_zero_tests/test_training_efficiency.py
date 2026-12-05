"""Unit tests for activation checkpointing and mixed-precision training (#529)."""

from __future__ import annotations

import unittest

import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.training_efficiency import benchmark_checkpointing_and_precision


class TrainingEfficiencyTests(unittest.TestCase):
    def test_activation_checkpointing_parity_and_memory_savings(self) -> None:
        torch.manual_seed(17)
        cfg = AIXZeroConfig(
            vocab_size=64,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            n_encoder_layers=2,
            n_recurrent_steps=3,
            n_decoder_layers=2,
            max_seq_len=32,
            use_moe=True,
            n_experts=2,
            moe_top_k=1,
        )
        m = AIXZeroModel(cfg)
        x = torch.randint(1, 60, (2, 16), dtype=torch.long)
        rep = benchmark_checkpointing_and_precision(m, x, x)

        base = rep["fp32_baseline"]
        ckpt = rep["fp32_checkpointed"]
        self.assertTrue(base["finite_grads"])
        self.assertTrue(ckpt["finite_grads"])
        self.assertLess(ckpt["max_grad_diff_vs_baseline"], 1e-5)
        self.assertLess(ckpt["saved_activation_bytes"], base["saved_activation_bytes"])
        self.assertGreater(ckpt["activation_memory_reduction_ratio"], 0.1)
        if rep["bf16_autocast"] is not None:
            self.assertTrue(rep["bf16_autocast"]["finite_grads"])


if __name__ == "__main__":
    unittest.main()
