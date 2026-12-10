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
from aix_zero.int4_quantization import (
    QuantizedInt4Linear,
    apply_int4_lora,
    benchmark_int4_vs_fp32,
    check_quantization_capabilities,
    load_safetensors_as_int4,
    merge_int4_lora_to_linear,
    quantize_aix_model_int4,
    set_int4_weight_cache,
    set_int4_weight_cache_budget,
)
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
                Path(tmp), steps=1, batch_limit=4, micro_batch_size=4, device="cpu", tier="tiny", tokenizer_mode="bpe", resume_if_exists=False
            )
            ad_fp = AIXZeroBackendAdapter(Path(pre["checkpoint_path"]), int4=False)
            ad_q4 = AIXZeroBackendAdapter(Path(pre["checkpoint_path"]), int4=True, auto_cache_mb=512.0)
            self.assertIsNotNone(ad_q4.quantization_summary)
            self.assertTrue(ad_q4.quantization_summary["weight_cache_enabled"])
            self.assertGreater(ad_q4.quantization_summary["compression_ratio"], 2.5)

            ad_q4_nocache = AIXZeroBackendAdapter(Path(pre["checkpoint_path"]), int4=True, auto_cache_mb=0.0)
            self.assertFalse(ad_q4_nocache.quantization_summary["weight_cache_enabled"])

            ids = torch.tensor([[1, 5, 8, 12]], dtype=torch.long)
            with torch.no_grad():
                l_fp = ad_fp.model(ids)["logits"].flatten()
                l_q4 = ad_q4.model(ids)["logits"].flatten()
            cos = float(F.cosine_similarity(l_fp, l_q4, dim=0).item())
            self.assertGreater(cos, 0.97)
            gen = ad_q4.generate("Q:PyTrain:Add two numbers", max_new_tokens=16)
            self.assertIn("completion", gen)

    def test_capabilities_int4_lora_and_quality_gate_525(self) -> None:
        caps = check_quantization_capabilities("cuda")
        self.assertIn(caps["resolved_device"], ("cpu", "cuda"))
        self.assertTrue(caps["native_int4_inference"])
        self.assertTrue(caps["native_int4_lora_training"])

        cfg = AIXZeroConfig(
            vocab_size=128,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_encoder_layers=1,
            n_recurrent_steps=1,
            n_decoder_layers=1,
            max_seq_len=32,
        )
        m = AIXZeroModel(cfg)
        ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

        pass_rep = benchmark_int4_vs_fp32(m, ids, group_size=32, min_cosine_similarity=0.95)
        self.assertTrue(pass_rep["accepted"])
        self.assertIsNone(pass_rep["rejection_reason"])
        self.assertGreater(pass_rep["quantization"]["compression_ratio"], 2.0)

        fail_rep = benchmark_int4_vs_fp32(m, ids, group_size=32, min_cosine_similarity=0.999999)
        self.assertFalse(fail_rep["accepted"])
        self.assertIsNotNone(fail_rep["rejection_reason"])

        lora_rep = apply_int4_lora(m, group_size=32, rank=4, alpha=8.0)
        self.assertEqual(lora_rep["qlora_backend"], "native_int4_lora")
        self.assertGreater(lora_rep["trainable_parameters"], 0)
        self.assertGreater(lora_rep["compression_ratio"], 2.0)

        loss = m(ids, labels=ids)["loss"]
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        non_none = [g for g in grads if g is not None]
        self.assertGreater(len(non_none), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in non_none))

        # #568: merge int4-LoRA back to nn.Linear preserving output parity
        with torch.no_grad():
            pre_merge = m(ids)["logits"].flatten()
        merged_count = merge_int4_lora_to_linear(m)
        self.assertGreater(merged_count, 0)
        with torch.no_grad():
            post_merge = m(ids)["logits"].flatten()
        self.assertTrue(torch.allclose(pre_merge, post_merge, atol=1e-5))

    def test_streaming_mmap_safetensors_int4_load_542(self) -> None:
        from safetensors.torch import save_file

        torch.manual_seed(5)
        cfg = AIXZeroConfig(
            vocab_size=128,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_encoder_layers=1,
            n_recurrent_steps=1,
            n_decoder_layers=1,
            max_seq_len=32,
        )
        src = AIXZeroModel(cfg)
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.no_grad():
            ref_logits = src(ids)["logits"].flatten()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.safetensors"
            save_file({k: v.detach().cpu().contiguous() for k, v in src.state_dict().items()}, str(ckpt))
            dst = AIXZeroModel(cfg)
            rep = load_safetensors_as_int4(dst, ckpt, group_size=32)
            self.assertGreater(rep["compression_ratio"], 2.0)
            self.assertGreater(rep["tensors_streamed"], 5)
            with torch.no_grad():
                q_logits = dst(ids)["logits"].flatten()
            cos = float(F.cosine_similarity(ref_logits, q_logits, dim=0).item())
            self.assertGreater(cos, 0.95)

            n_cached = set_int4_weight_cache(dst, True)
            self.assertGreater(n_cached, 0)
            with torch.no_grad():
                c_logits = dst(ids)["logits"].flatten()
            self.assertTrue(torch.allclose(q_logits, c_logits, atol=1e-4, rtol=1e-4))
            set_int4_weight_cache(dst, False)

            bud = set_int4_weight_cache_budget(dst, max_cache_mb=0.05)
            self.assertGreaterEqual(bud["cached_layers"], 1)
            self.assertLessEqual(bud["cached_mb"], 0.05)

            # #611: Hot-swappable per-bin int4-LoRA adapter bank
            from aix_zero.int4_quantization import BinLoRAAdapterBank, extract_int4_lora_state
            apply_int4_lora(dst, group_size=32, rank=4, alpha=8.0)
            for mod in dst.modules():
                if hasattr(mod, "lora_B"):
                    with torch.no_grad():
                        mod.lora_B.fill_(0.05)
            state_py = extract_int4_lora_state(dst)
            bank = BinLoRAAdapterBank()
            n_bytes = bank.register_bin("python", state_py)
            self.assertGreater(n_bytes, 0)
            bank.save_bin("python", Path(tmp) / "python_lora.safetensors")
            bank.activate_bin(dst, None)
            with torch.no_grad():
                base_out = dst(ids)["logits"].flatten()
            bank2 = BinLoRAAdapterBank()
            bank2.load_bin("python", Path(tmp) / "python_lora.safetensors")
            act = bank2.activate_bin(dst, "python")
            self.assertEqual(act["active_bin"], "python")
            with torch.no_grad():
                py_out = dst(ids)["logits"].flatten()
            self.assertGreater((py_out - base_out).abs().max().item(), 1e-3)

            # #620: fp16 adapter storage is 2x smaller than fp32
            n_fp32 = bank.register_bin("python_fp32", state_py, dtype="fp32")
            self.assertEqual(n_bytes * 2, n_fp32)

    def test_native_int4_kernel_parity(self) -> None:
        from aix_zero.int4_native_kernel import native_kernel_available
        from aix_zero.int4_quantization import BinLoRAAdapterBank

        lin = nn.Linear(128, 64)
        q = QuantizedInt4Linear.from_linear(lin, group_size=32)
        w_nat = q.dequantize_weight(use_native=True)
        w_py = q.dequantize_weight(use_native=False)
        self.assertTrue(torch.allclose(w_nat, w_py, atol=1e-6))
        if native_kernel_available():
            self.assertLess((w_nat - w_py).abs().max().item(), 1e-6)
            x = torch.randn(2, 8, 128)
            y_nat = q(x)
            y_py = F.linear(x, w_py, q.bias)
            self.assertLess((y_nat - y_py).abs().max().item(), 1e-4)
            # #696: batch_rows==1 cblas_sgemv fast path parity
            x1 = torch.randn(1, 1, 128)
            self.assertLess((q(x1) - F.linear(x1, w_py, q.bias)).abs().max().item(), 1e-4)

        # #656-#737: _forward_tiled + streaming int4 + build_int4_model_from_config + estimate_int4_ram_mb
        from aix_zero.int4_quantization import build_int4_model_from_config, cast_model_fp16, estimate_int4_ram_mb, freeze_base_for_lora, model_memory_footprint_mb, quantize_module_tree_int4_streaming, release_int4_runtime_memory, save_model_fp16
        from aix_zero.scaled_pretraining import build_tiny_ci_config
        b_res = build_int4_model_from_config(build_tiny_ci_config(128, max_seq_len=64), group_size=32)
        self.assertGreater(b_res["quantization"]["layers_quantized"], 5)
        ram_rep = estimate_int4_ram_mb(b_res["model"])
        self.assertLess(ram_rep["int4_weights_mb"], ram_rep["fp32_equiv_mb"])
        from aix_zero.decoding_stages import kv_cache_memory_bytes, quantize_past_kv_int8
        stream_seq = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))
        s_rep = quantize_module_tree_int4_streaming(stream_seq, group_size=32)
        self.assertEqual(s_rep["layers_quantized"], 2)
        self.assertEqual(stream_seq(torch.randn(1, 64)).shape, (1, 32))
        q_big = QuantizedInt4Linear.from_linear(nn.Linear(64, 1024), group_size=32)
        q_big.set_weight_cache(True)
        y_big_tiled = q_big._forward_tiled(torch.randn(1, 4, 64))
        self.assertEqual(y_big_tiled.shape, (1, 4, 1024))
        self.assertEqual(release_int4_runtime_memory(q_big), 1)
        fp = model_memory_footprint_mb(q_big)
        self.assertGreater(fp["buffers_mb"], 0.0)
        frz = freeze_base_for_lora(q_big)
        self.assertEqual(frz["trainable_params"], 0)
        lin_fp16 = nn.Linear(32, 32)
        self.assertGreater(cast_model_fp16(lin_fp16), 0)
        self.assertEqual(lin_fp16.weight.dtype, torch.float16)
        with tempfile.TemporaryDirectory() as tmp_fp16:
            fp16_p = save_model_fp16(lin_fp16, Path(tmp_fp16) / "m_fp16.safetensors")
            self.assertTrue(fp16_p.is_file())
        kv_raw = torch.randn(1, 2, 16, 16)
        kv_q8 = quantize_past_kv_int8(kv_raw)
        self.assertIs(quantize_past_kv_int8(kv_q8), kv_q8)
        self.assertLess(kv_cache_memory_bytes(kv_q8), kv_cache_memory_bytes(kv_raw))

        # #630, #647: Bounded LRU eviction + lazy disk-backed reload + compact_int4_lora_state
        from aix_zero.int4_quantization import checkpoint_disk_savings_mb, compact_int4_lora_state, estimate_moe_active_ram_mb
        moe_ram = estimate_moe_active_ram_mb(lin_fp16)
        self.assertLessEqual(moe_ram["active_ram_ratio"], 1.0)
        disk_rep = checkpoint_disk_savings_mb(lin_fp16)
        self.assertGreater(disk_rep["int4_vs_fp32_ratio"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            bank = BinLoRAAdapterBank(max_cached_bins=1)
            t1 = {"a.lora_A": torch.ones(2, 4), "a.lora_B": torch.ones(4, 2), "z.lora_A": torch.ones(2, 4), "z.lora_B": torch.zeros(4, 2)}
            t2 = {"a.lora_A": torch.zeros(2, 4), "a.lora_B": torch.zeros(4, 2)}
            comp_t1 = compact_int4_lora_state(t1)
            self.assertEqual(set(comp_t1.keys()), {"a.lora_A", "a.lora_B"})
            bank.register_bin("b1", comp_t1)
            bank.save_bin("b1", Path(tmp) / "b1.safetensors")
            bank.register_bin("b2", t2)
            bank.save_bin("b2", Path(tmp) / "b2.safetensors")
            self.assertEqual(bank.cached_bins(), ["b2"])
            self.assertEqual(bank.list_bins(), ["b1", "b2"])
            from aix_zero.int4_quantization import estimate_lora_bank_mb, estimate_lora_merge_savings_mb, estimate_peak_training_ram_mb, estimate_total_system_ram_mb
            self.assertGreaterEqual(estimate_lora_bank_mb(bank)["cached_ram_mb"], 0.0)
            self.assertGreaterEqual(estimate_lora_merge_savings_mb(bank)["saved_mb"], 0.0)
            self.assertGreater(estimate_total_system_ram_mb(lin_fp16, bank=bank)["combined_mb"], 0.0)
            self.assertGreater(estimate_peak_training_ram_mb(AIXZeroConfig(vocab_size=128, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64))["estimated_peak_mb"], 0.0)


if __name__ == "__main__":
    unittest.main()
