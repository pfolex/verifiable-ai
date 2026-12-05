"""Contract tests for Unified Backend Interface & HF/Mergekit Compatibility Validator (`#438` & `#439`)."""
import json
from pathlib import Path
import tempfile
import unittest

from aix_zero.backend_interface import (
    AIXZeroBackendAdapter,
    HuggingFaceBackendAdapter,
    validate_hf_or_mergekit_model_dir,
)
from aix_zero.meta_ai_autopilot import REPO_ROOT


class BackendInterfaceTests(unittest.TestCase):
    def test_aix_zero_backend_adapter_contract(self):
        ckpt = REPO_ROOT / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"
        adapter = AIXZeroBackendAdapter(ckpt)
        info = adapter.inspect_model()
        self.assertEqual(info["backend"], "aix_zero_native")
        self.assertEqual(info["checkpoint_format"], "aix_zero_safetensors")
        self.assertGreater(info["physical_parameters"], 500000)
        self.assertTrue(info["memory_values_are_estimates"])

        gen = adapter.generate("Q:MetaScale:C=144;N=4->D_opt?", max_new_tokens=16)
        self.assertEqual(gen["assistance_mode"], "neural_only")
        self.assertIn("completion", gen)

        tr = adapter.train_step(
            [{"prompt": "Q:MetaScale:C=144;N=4->D_opt?", "completion": "<think>6*4=24;144/24=6</think><ans>6</ans>"}],
            lr=1e-3,
            steps=2,
        )
        self.assertLessEqual(tr["post_loss"], tr["pre_loss"])

    def test_aix_zero_backend_rejects_gguf_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "model.gguf"
            gguf.write_bytes(b"GGUF")
            with self.assertRaisesRegex(ValueError, "GGUF"):
                AIXZeroBackendAdapter(gguf)

    def test_hf_validator_rejects_gguf_missing_shards_and_unsupported_arch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. Rejects GGUF directory
            (d / "model.gguf").write_bytes(b"GGUF")
            with self.assertRaisesRegex(ValueError, "Ollama/GGUF"):
                validate_hf_or_mergekit_model_dir(d)
            (d / "model.gguf").unlink()

            # 2. Rejects unsupported architecture
            (d / "config.json").write_text(json.dumps({"model_type": "unsupported_arch"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported model_type"):
                validate_hf_or_mergekit_model_dir(d)

            # 3. Rejects missing shard referenced by index
            (d / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen2",
                        "vocab_size": 1000,
                        "max_position_embeddings": 2048,
                        "num_hidden_layers": 2,
                        "hidden_size": 128,
                        "rope_theta": 10000.0,
                    }
                ),
                encoding="utf-8",
            )
            (d / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001-of-00002.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Missing safetensors shards"):
                validate_hf_or_mergekit_model_dir(d)

    def test_hf_validator_accepts_tiny_compatible_mergekit_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen2",
                        "architectures": ["Qwen2ForCausalLM"],
                        "vocab_size": 1000,
                        "max_position_embeddings": 2048,
                        "num_hidden_layers": 2,
                        "hidden_size": 128,
                        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
                    }
                ),
                encoding="utf-8",
            )
            (d / "model.safetensors").write_bytes(b"stub_safetensors_bytes")
            (d / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<|endoftext|>", "chat_template": "{{ messages }}"}),
                encoding="utf-8",
            )
            (d / "mergekit_config.yml").write_text(
                "models:\n  - model: Qwen/Qwen2.5-0.5B-Instruct\nmerge_method: ties\n",
                encoding="utf-8",
            )
            adapter = HuggingFaceBackendAdapter(d, requested_device="cpu")
            info = adapter.inspect_model()
            self.assertTrue(info["valid"])
            self.assertEqual(info["compatibility_status"], "TESTED_SUPPORTED")
            self.assertTrue(info["mergekit_lineage"]["is_mergekit_export"])
            self.assertEqual(info["mergekit_lineage"]["parent_models"], ["Qwen/Qwen2.5-0.5B-Instruct"])
            self.assertFalse(info["trust_remote_code"])
            self.assertTrue(info["memory_values_are_estimates"])

            # Verify actionable dependency error when transformers/peft are unavailable
            try:
                adapter.train_step([{"prompt": "hi", "completion": "hello"}], steps=1)
            except RuntimeError as exc:
                self.assertIn("requirements-training.txt", str(exc))

            # Verify reload_artifact rejects missing weights, base mismatch, and non-finite weights (#446)
            ad_dir = d / "bad_adapter"
            ad_dir.mkdir()
            (ad_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": str(d)}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Missing adapter_model"):
                adapter.reload_artifact(ad_dir)

            import torch
            from safetensors.torch import save_file
            save_file({"w": torch.tensor([float("nan")])}, str(ad_dir / "adapter_model.safetensors"))
            with self.assertRaisesRegex(ValueError, "non-finite"):
                adapter.reload_artifact(ad_dir)

            save_file({"w": torch.tensor([1.0])}, str(ad_dir / "adapter_model.safetensors"))
            (ad_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "/other/wrong_base"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "base mismatch"):
                adapter.reload_artifact(ad_dir)

            (ad_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": str(d)}), encoding="utf-8"
            )
            reloaded = adapter.reload_artifact(ad_dir)
            self.assertTrue(reloaded["adapter_bound_to_generation"])
            self.assertEqual(adapter.inspect_model()["active_adapter_path"], str(ad_dir.resolve()))

    def test_hf_persistent_lifecycle_and_adapter_invalidation_524(self) -> None:
        import sys
        import types
        from unittest.mock import patch
        from safetensors.torch import save_file
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "hf_model"
            d.mkdir()
            (d / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen2",
                        "architectures": ["Qwen2ForCausalLM"],
                        "vocab_size": 1000,
                        "max_position_embeddings": 2048,
                        "num_hidden_layers": 2,
                        "hidden_size": 128,
                        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
                    }
                ),
                encoding="utf-8",
            )
            (d / "model.safetensors").write_bytes(b"stub_safetensors_bytes")
            (d / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<|endoftext|>", "chat_template": "{{ messages }}"}),
                encoding="utf-8",
            )
            ad_dir = Path(tmp) / "adapter_1"
            ad_dir.mkdir()
            (ad_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": str(d)}), encoding="utf-8"
            )
            save_file({"w": torch.tensor([1.0])}, str(ad_dir / "adapter_model.safetensors"))

            adapter = HuggingFaceBackendAdapter(d, requested_device="cpu")
            counts = {"model_loads": 0, "peft_loads": 0}

            class _FakeInputs(dict):
                def to(self, _dev):
                    return self

            class _FakeTok:
                eos_token_id = 2

                def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                    return msgs[0]["content"]

                def __call__(self, text, return_tensors="pt", return_token_type_ids=False):
                    return _FakeInputs({"input_ids": torch.tensor([[1, 5]], dtype=torch.long)})

                def decode(self, ids, skip_special_tokens=True):
                    return "ok"

            class _FakeModel:
                device = torch.device("cpu")

                def eval(self):
                    return self

                def generate(self, **kwargs):
                    return torch.tensor([[1, 5, 9]], dtype=torch.long)

            fake_runtime = types.SimpleNamespace(
                model_for=lambda _cfg: (counts.__setitem__("model_loads", counts["model_loads"] + 1) or _FakeModel()),
                tokenizer_for=lambda _cfg: _FakeTok(),
            )
            fake_peft = types.SimpleNamespace(
                PeftModel=types.SimpleNamespace(
                    from_pretrained=lambda m, _p, is_trainable=False: (
                        counts.__setitem__("peft_loads", counts["peft_loads"] + 1) or m
                    )
                )
            )

            with patch.dict(sys.modules, {"aix_training_runtime": fake_runtime}), patch.object(
                adapter, "_require_hf_dependencies", return_value=(None, None, fake_peft)
            ):
                r1 = adapter.generate("hello")
                r2 = adapter.generate("world")
                self.assertEqual(r1["completion"], "ok")
                self.assertEqual(r2["completion"], "ok")
                self.assertEqual(counts["model_loads"], 1)
                self.assertGreaterEqual(adapter.lifecycle_stats()["cache_hits"], 1)

                adapter.reload_artifact(ad_dir)
                self.assertFalse(adapter.lifecycle_stats()["loaded"])
                r3 = adapter.generate("with adapter")
                self.assertTrue(r3["adapter_loaded"])
                self.assertEqual(counts["model_loads"], 2)
                self.assertEqual(counts["peft_loads"], 1)
                self.assertTrue(adapter.unload_cached_model())
                self.assertFalse(adapter.lifecycle_stats()["loaded"])


if __name__ == "__main__":
    unittest.main()
