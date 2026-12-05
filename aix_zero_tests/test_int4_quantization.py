"""Unit tests for native group-wise int4 weight-only quantization (#522)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.int4_quantization import QuantizedInt4Linear, quantize_aix_model_int4
from aix_zero.scaled_pretraining import build_scaled_100m_moe_config, run_scaled_30m_pretraining


class Int4QuantizationTests(unittest.TestCase):
    def test_quantized_int4_linear_accuracy_and_packing(self) -> None:
        torch.manual_seed(0)
        lin = nn.Linear(64, 32, bias=True)
        q = QuantizedInt4Linear.from_linear(lin, group_size=32)
        x = torch.randn(2, 5, 64)
        with torch.no_grad():
            y_fp32 = lin(x)
            y_int4 = q(x)
        cos = float(F.cosine_similarity(y_fp32.flatten(), y_int4.flatten(), dim=0).item())
        self.assertGreater(cos, 0.99)

    def test_100m_moe_int4_compression_ratio(self) -> None:
        cfg = build_scaled_100m_moe_config(vocab_size=1024, max_seq_len=256)
        m = AIXZeroModel(cfg)
        rep = quantize_aix_model_int4(m, group_size=32)
        self.assertGreater(rep["layers_quantized"], 20)
        self.assertGreater(rep["compression_ratio"], 5.0)

    def test_backend_adapter_int4_generation_and_kv_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pre = run_scaled_30m_pretraining(
                Path(tmp), steps=1, batch_limit=4, micro_batch_size=4, device="cpu", tier="8m", tokenizer_mode="bpe", resume_if_exists=False
            )
            ad_fp = AIXZeroBackendAdapter(Path(pre["checkpoint_path"]), int4=False)
            ad_q4 = AIXZeroBackendAdapter(Path(pre["checkpoint_path"]), int4=True)
            self.assertIsNotNone(ad_q4.quantization_summary)
            self.assertGreater(ad_q4.quantization_summary["compression_ratio"], 4.0)

            ids = torch.tensor([[1, 5, 8, 12]], dtype=torch.long)
            with torch.no_grad():
                l_fp = ad_fp.model(ids)["logits"].flatten()
                l_q4 = ad_q4.model(ids)["logits"].flatten()
            cos = float(F.cosine_similarity(l_fp, l_q4, dim=0).item())
            self.assertGreater(cos, 0.97)
            gen = ad_q4.generate("Q:PyTrain:Add two numbers", max_new_tokens=16)
            self.assertIn("completion", gen)


if __name__ == "__main__":
    unittest.main()
