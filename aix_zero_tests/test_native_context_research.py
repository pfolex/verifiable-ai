import tempfile
import unittest
from pathlib import Path

from aix_zero.native_context_research import evaluate_bpe_checkpoint_context_ruler, evaluate_staged_native_context


class NativeContextResearchTests(unittest.TestCase):
    def test_staged_native_context_audit_and_honest_no_go_for_1m(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = evaluate_staged_native_context(Path(tmp) / "native_ctx.json")
            self.assertFalse(rep["native_1m_verified"])
            self.assertEqual(rep["feasibility_verdict"], "NO_GO_FOR_NATIVE_1M_ON_CURRENT_817K_CPU_MODEL")
            executed = [s for s in rep["stages"] if s["executed"]]
            rejected = [s for s in rep["stages"] if not s["executed"]]
            self.assertEqual([s["target_tokens"] for s in executed], [32, 96])
            self.assertTrue(all(s["finite_logits"] for s in executed))
            self.assertEqual([s["target_tokens"] for s in rejected], [8192, 32768, 131072, 1_000_000])
            self.assertTrue((Path(tmp) / "native_ctx.json").is_file())

    def test_bpe_checkpoint_context_ruler_513(self) -> None:
        from aix_zero.scaled_pretraining import run_scaled_30m_pretraining

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            pre = run_scaled_30m_pretraining(
                ckpt_dir, steps=1, batch_limit=4, micro_batch_size=4, device="cpu", tier="8m", tokenizer_mode="bpe", resume_if_exists=False
            )
            rep = evaluate_bpe_checkpoint_context_ruler(
                Path(pre["checkpoint_path"]),
                lengths=(128, 512, 1024, 2048),
                output_path=Path(tmp) / "ruler.json",
            )
            self.assertEqual(rep["native_max_seq_len"], 1024)
            executed = [s for s in rep["stages"] if s["executed"]]
            skipped = [s for s in rep["stages"] if not s["executed"]]
            self.assertEqual([s["target_tokens"] for s in executed], [128, 512, 1024])
            self.assertEqual([s["target_tokens"] for s in skipped], [2048])
            self.assertTrue((Path(tmp) / "ruler.json").is_file())


if __name__ == "__main__":
    unittest.main()
