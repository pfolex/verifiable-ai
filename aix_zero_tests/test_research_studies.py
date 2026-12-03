import tempfile
import unittest
from pathlib import Path

from aix_zero.coding_three_arm_study import run_coding_three_arm_study
from aix_zero.learning_reproduction_study import run_preregistered_learning_study
from aix_zero.scaled_pretraining import run_scaled_30m_pretraining


REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT = REPO_ROOT / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"


class ResearchStudiesTests(unittest.TestCase):
    def test_controlled_validation_and_compute_telemetry_510(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_scaled_30m_pretraining(
                Path(tmp),
                steps=2,
                batch_limit=8,
                micro_batch_size=4,
                tier="8m",
                tokenizer_mode="bpe",
                include_subject_packs=False,
                include_hf_train_splits=False,
                resume_if_exists=False,
            )
            self.assertIsNotNone(rep["fixed_val_loss_before"])
            self.assertIsNotNone(rep["fixed_val_loss_after"])
            self.assertGreater(rep["estimated_flops_6nt"], 0)
            self.assertGreater(rep["throughput_tokens_per_sec"], 0)
            self.assertGreater(rep["peak_rss_mb"], 0)

    def test_preregistered_learning_study_508(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_preregistered_learning_study(
                checkpoint_path=CKPT,
                output_dir=Path(tmp),
                seeds=(42, 101, 2026),
                steps=2,
            )
            self.assertEqual(len(rep["seed_runs"]), 3)
            self.assertIn(rep["summary"]["decision"], ("IMPROVED_REPRODUCIBLE", "NO_SIGNIFICANT_GAIN"))
            self.assertTrue((Path(tmp) / "learning_reproduction_report.json").is_file())

    def test_coding_three_arm_study_509(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_coding_three_arm_study(
                checkpoint_path=CKPT,
                repo_root=REPO_ROOT,
                output_dir=Path(tmp),
                train_steps=2,
            )
            self.assertEqual(rep["arms"]["base_model"]["verified"], 0)
            self.assertEqual(rep["arms"]["untrained_aix_agent"]["verified"], 6)
            self.assertEqual(rep["arms"]["trained_aix_agent"]["verified"], 6)
            self.assertIn("neural_only_mbpp_eval", rep)
            self.assertIn("base_model", rep["neural_only_mbpp_eval"])
            self.assertIn("trained_aix_agent", rep["neural_only_mbpp_eval"])
            self.assertTrue((Path(tmp) / "coding_three_arm_study_report.json").is_file())

    def test_kv_cache_equivalence_and_long_generation(self) -> None:
        import torch
        from aix_zero.architecture import AIXZeroConfig, AIXZeroModel

        torch.manual_seed(7)
        for use_ptr in (False, True):
            cfg = AIXZeroConfig(
                vocab_size=134,
                d_model=64,
                n_heads=4,
                n_kv_heads=2,
                d_ff=128,
                n_encoder_layers=1,
                n_recurrent_steps=3,
                n_decoder_layers=1,
                max_seq_len=512,
                use_prompt_pointer=use_ptr,
                use_key_ngram_conv=use_ptr,
            )
            model = AIXZeroModel(cfg)
            model.eval()
            ids = torch.randint(1, 134, (1, 18), dtype=torch.long)
            with torch.no_grad():
                full_logits = model(ids)["logits"]
                res, cache = model.forward_step_cached(ids[:, :12], past_key_values=None)
                step_logits = [res["logits"]]
                for pos in range(12, 18):
                    res, cache = model.forward_step_cached(ids[:, pos : pos + 1], past_key_values=cache)
                    step_logits.append(res["logits"])
                cat_logits = torch.cat(step_logits, dim=1)
                self.assertTrue(torch.allclose(full_logits, cat_logits, atol=1e-4, rtol=1e-4))

            prompt = ids[0, :16].tolist()
            ids_cached, val_c, _ = model.generate_verified(
                prompt, eos_id=2, max_new_tokens=64, temperature=0.0, use_cache=True
            )
            ids_uncached, val_u, _ = model.generate_verified(
                prompt, eos_id=2, max_new_tokens=64, temperature=0.0, use_cache=False
            )
            self.assertEqual(ids_cached, ids_uncached)
            self.assertAlmostEqual(val_c, val_u, places=5)

    def test_bpe_checkpoint_adapter_loading(self) -> None:
        from aix_zero.backend_interface import AIXZeroBackendAdapter
        from aix_zero.scaled_pretraining import run_scaled_30m_pretraining

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rep = run_scaled_30m_pretraining(
                output_dir=out,
                steps=1,
                batch_limit=4,
                micro_batch_size=4,
                device="cpu",
                tier="8m",
                tokenizer_mode="bpe",
                resume_if_exists=False,
            )
            ad = AIXZeroBackendAdapter(Path(rep["checkpoint_path"]))
            info = ad.inspect_model()
            self.assertEqual(info["vocab_size"], 1024)
            self.assertEqual(info["context_limit"], 1024)
            self.assertEqual(info["physical_parameters"], rep["physical_parameters"])
            gen = ad.generate("Q:PyTrain:Add two numbers", max_new_tokens=8)
            self.assertIn("completion", gen)

    def test_sequence_packing_510(self) -> None:
        from aix_zero.scaled_pretraining import pack_encoded_sequences

        encoded = [([1, 2, 3], [0, 2, 3]), ([4, 5, 6, 7], [0, 0, 6, 7]), ([8, 9], [0, 9])]
        packed = pack_encoded_sequences(encoded, max_seq_len=7)
        self.assertEqual(len(packed), 2)
        self.assertEqual(packed[0], ([1, 2, 3, 4, 5, 6, 7], [0, 2, 3, 0, 0, 6, 7]))
        self.assertEqual(packed[1], ([8, 9], [0, 9]))

    def test_100m_moe_config_and_streaming_shards(self) -> None:
        import json
        from aix_zero.architecture import AIXZeroModel
        from aix_zero.scaled_pretraining import build_scaled_100m_moe_config, iter_streaming_jsonl_corpus

        cfg = build_scaled_100m_moe_config(vocab_size=32768, max_seq_len=2048)
        m = AIXZeroModel(cfg)
        counts = m.count_parameters()
        self.assertGreaterEqual(counts["total_parameters"], 100_000_000)
        self.assertTrue(cfg.use_moe)
        self.assertEqual(cfg.n_experts, 16)
        self.assertEqual(cfg.moe_top_k, 2)

        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "shard.jsonl"
            shard.write_text(
                json.dumps({"prompt": "Q:1", "completion": "A:1"}) + "\n" +
                json.dumps({"text": "def f(x): return x + 1"}) + "\n",
                encoding="utf-8",
            )
            streamed = list(iter_streaming_jsonl_corpus([shard], max_items=5))
            self.assertEqual(len(streamed), 2)
            self.assertEqual(streamed[0]["completion"], "A:1")
            self.assertEqual(streamed[1]["prompt"], "")


if __name__ == "__main__":
    unittest.main()
