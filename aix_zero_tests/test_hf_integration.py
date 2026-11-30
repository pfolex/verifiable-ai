import hashlib
import json
import tempfile
import unittest
from pathlib import Path


def _hf_available() -> bool:
    try:
        import peft  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def _create_tiny_hf_qwen2_dir(model_dir: Path) -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    vocab = {
        "<unk>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<pad>": 3,
        "<|user|>": 4,
        "<|assistant|>": 5,
        "hello": 6,
        "world": 7,
        "solve": 8,
        "2+2": 9,
        "4": 10,
        "alpha": 11,
        "beta": 12,
        "gamma": 13,
    }
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
        chat_template=(
            "{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} {% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}"
        ),
    )
    tok.save_pretrained(str(model_dir))

    cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=3,
    )
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(str(model_dir), safe_serialization=True)
    return model_dir


@unittest.skipUnless(_hf_available(), "requires transformers and peft")
class HuggingFaceIntegrationTests(unittest.TestCase):
    def test_native_chat_template_and_family_separation_with_tiny_hf_tokenizer(self) -> None:
        from aix_zero.backend_interface import HuggingFaceBackendAdapter
        from aix_zero.user_dataset_loader import load_and_validate_user_jsonl_dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = _create_tiny_hf_qwen2_dir(root / "tiny_qwen2")
            adapter = HuggingFaceBackendAdapter(model_dir, requested_device="cpu")

            rendered = adapter.render_messages([{"role": "user", "content": "solve 2+2"}])
            self.assertIn("<|user|> solve 2+2", rendered)
            self.assertTrue(rendered.endswith("<|assistant|>"))

            ds_path = root / "user_ds.jsonl"
            rows = [
                {
                    "task_id": "t1",
                    "messages": [{"role": "user", "content": "solve 2+2"}],
                    "target": "4",
                    "source": "unit_test",
                    "license": "MIT",
                    "task_family": "arith_add",
                    "split": "train",
                },
                {
                    "task_id": "t2",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "target": "alpha",
                    "source": "unit_test",
                    "license": "MIT",
                    "task_family": "greeting",
                    "split": "development",
                },
                {
                    "task_id": "t3",
                    "messages": [{"role": "user", "content": " ".join(["hello"] * 80)}],
                    "target": "beta",
                    "source": "unit_test",
                    "license": "MIT",
                    "task_family": "overlength_fam",
                    "split": "train",
                },
            ]
            ds_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rep = load_and_validate_user_jsonl_dataset(
                ds_path,
                backend=adapter,
                max_seq_len=64,
                enforce_disjoint_families=True,
            )
            self.assertEqual(len(rep["accepted_by_split"]["train"]), 1)
            self.assertEqual(len(rep["accepted_by_split"]["development"]), 1)
            self.assertEqual(len(rep["manifest"]["exclusions"]["overlength_target"]), 1)

    def test_hf_peft_train_reload_generation_and_mismatch_rejection(self) -> None:
        import torch
        from aix_zero.adapter_export import export_verified_adapter_bundle
        from aix_zero.backend_interface import HuggingFaceBackendAdapter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = _create_tiny_hf_qwen2_dir(root / "tiny_qwen2")
            base_weights = model_dir / "model.safetensors"
            base_sha_before = hashlib.sha256(base_weights.read_bytes()).hexdigest()

            trainer = HuggingFaceBackendAdapter(model_dir, requested_device="cpu")
            ad_dir = root / "trained_adapter"
            train_res = trainer.train_step(
                [{"prompt": "solve 2+2", "completion": "4"}],
                lr=5e-3,
                steps=3,
                rank=4,
                output_adapter_dir=ad_dir,
            )
            self.assertTrue((ad_dir / "adapter_config.json").is_file())
            self.assertIsNotNone(train_res["post_loss"])
            self.assertEqual(hashlib.sha256(base_weights.read_bytes()).hexdigest(), base_sha_before)

            base_backend = HuggingFaceBackendAdapter(model_dir, requested_device="cpu")
            cand_backend = HuggingFaceBackendAdapter(model_dir, requested_device="cpu")
            reload_info = cand_backend.reload_artifact(ad_dir)
            self.assertTrue(reload_info["reloaded"])
            self.assertEqual(reload_info["artifact"], str(ad_dir.resolve()))

            # Verify candidate generation runs with adapter_loaded=True and base_backend stays adapter_loaded=False
            base_gen = base_backend.generate("solve 2+2", max_new_tokens=4)
            cand_gen = cand_backend.generate("solve 2+2", max_new_tokens=4)
            self.assertFalse(base_gen["adapter_loaded"])
            self.assertTrue(cand_gen["adapter_loaded"])

            # Verify clean reload in a fresh backend produces identical candidate logits
            cand_reloaded = HuggingFaceBackendAdapter(model_dir, requested_device="cpu")
            cand_reloaded.reload_artifact(ad_dir)
            m1, tok1 = cand_backend._load_active_model()
            m2, _ = cand_reloaded._load_active_model()
            ids = tok1(cand_backend.render_prompt("solve 2+2"), return_tensors="pt")["input_ids"]
            with torch.no_grad():
                diff = float((m1(ids).logits - m2(ids).logits).abs().max().item())
            self.assertLessEqual(diff, 1e-5)

            # Verify export bundle stages atomically and rejects base mismatch on reload
            exp_dir = root / "exported_bundle"
            export_verified_adapter_bundle(
                source_path=ad_dir,
                output_dir=exp_dir,
                base_identity={"model_dir": str(model_dir)},
                training_recipe={"steps": 3, "lr": 5e-3},
                dataset_provenance={"source": "unit_test"},
                evaluation_summary={"pre_loss": train_res["pre_loss"], "post_loss": train_res["post_loss"]},
            )
            self.assertTrue((exp_dir / "export_manifest.json").is_file())

            bad_ad = root / "bad_adapter"
            bad_ad.mkdir()
            (bad_ad / "adapter_model.safetensors").write_bytes((ad_dir / "adapter_model.safetensors").read_bytes())
            bad_cfg = json.loads((ad_dir / "adapter_config.json").read_text())
            bad_cfg["base_model_name_or_path"] = "/nonexistent/wrong_base_model"
            (bad_ad / "adapter_config.json").write_text(json.dumps(bad_cfg))
            with self.assertRaises(ValueError):
                cand_backend.reload_artifact(bad_ad)


if __name__ == "__main__":
    unittest.main()
