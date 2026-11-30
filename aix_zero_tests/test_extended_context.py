import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from aix_zero.aix_ctl import main as aix_main
from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.benchmark_baseline import load_v11
from aix_zero.lm_eval_integration import AIXLMEvalBackend


CKPT = Path(__file__).resolve().parents[1] / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"
GSM8K_SAMPLE = Path(__file__).resolve().parents[1] / "aix_zero/benchmarks/gsm8k_pinned_sample.jsonl"


class ExtendedContextTests(unittest.TestCase):
    def test_extend_context_512_and_2048_forward_and_generate(self) -> None:
        model, tok = load_v11(CKPT)
        orig_keys = list(model.state_dict().keys())

        info_512 = model.extend_context(512, rope_scaling_type="ntk")
        self.assertEqual(info_512["max_seq_len"], 512)
        self.assertEqual(model.config.max_seq_len, 512)
        self.assertEqual(list(model.state_dict().keys()), orig_keys)

        x_512 = torch.randint(1, tok.vocab_size, (1, 512), dtype=torch.long)
        with torch.no_grad():
            out_512 = model(x_512)
        self.assertTrue(torch.isfinite(out_512["logits"]).all())
        self.assertEqual(tuple(out_512["logits"].shape), (1, 512, model.config.vocab_size))

        info_2048 = model.extend_context(2048, rope_scaling_type="ntk")
        self.assertEqual(info_2048["max_seq_len"], 2048)
        x_2048 = torch.randint(1, tok.vocab_size, (1, 2048), dtype=torch.long)
        with torch.no_grad():
            out_2048 = model(x_2048)
        self.assertTrue(torch.isfinite(out_2048["logits"]).all())
        self.assertEqual(tuple(out_2048["logits"].shape), (1, 2048, model.config.vocab_size))

        # Prompt > 112 tokens can now generate without hitting the old 112-token ceiling
        prompt_ids = [tok.bos_id] + [3] * 150
        gen_ids, _, _ = model.generate_verified(prompt_ids, eos_id=tok.eos_id, max_new_tokens=8)
        self.assertGreater(len(gen_ids), 151)

    def test_lm_eval_backend_unblocked_at_512(self) -> None:
        lm_backend = AIXLMEvalBackend(
            CKPT,
            raise_on_overlength=False,
            max_seq_len=512,
            rope_scaling_type="ntk",
        )
        rows = [json.loads(line) for line in GSM8K_SAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()]
        reqs = [SimpleNamespace(args=(f"Question: {r['prompt']}\nAnswer:", {"until": ["\n"], "max_gen_toks": 16})) for r in rows]
        outs = lm_backend.generate_until(reqs)
        self.assertEqual(len(outs), len(rows))
        self.assertEqual(len(lm_backend.overlength_records), 0)
        self.assertEqual(lm_backend.max_length, 512)

    def test_cli_context_in_and_context_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            doc_path = tmp_path / "doc.txt"
            doc_path.write_text("alpha beta gamma delta " * 200, encoding="utf-8")
            ws_dir = tmp_path / "ws"
            art_dir = tmp_path / "art"

            rc_in = aix_main([
                "context-in",
                "--workspace-dir", str(ws_dir),
                "--input-file", str(doc_path),
                "--query", "alpha beta",
                "--native-context", "2048",
                "--answer",
            ])
            self.assertEqual(rc_in, 0)
            self.assertTrue((ws_dir / "workspace_index_manifest.json").is_file())

            rc_out = aix_main([
                "context-out",
                "--artifact-dir", str(art_dir),
                "--sections", "4",
                "--tokens-per-section", "64",
                "--max-total-tokens", "1000000",
                "--native-context", "2048",
            ])
            self.assertEqual(rc_out, 0)
            self.assertTrue((art_dir / "generation_state.json").is_file())
            self.assertTrue((art_dir / "artifact.md").is_file())


if __name__ == "__main__":
    unittest.main()
