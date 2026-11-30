import tempfile
import unittest
from pathlib import Path

from aix_zero.lm_eval_integration import (
    AIXLMEvalBackend,
    PINNED_LM_EVAL_HARNESS_REV,
    run_paired_lm_eval_comparison,
)


class LMEvalIntegrationTests(unittest.TestCase):
    def test_lm_eval_backend_contract_and_paired_gsm8k_sample_run(self) -> None:
        ckpt = Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors")
        backend = AIXLMEvalBackend(ckpt, assistance_mode="neural_only")

        gens = backend.generate_until([{"prompt": "Q:Word:2+3?", "max_gen_toks": 12}])
        self.assertEqual(len(gens), 1)
        self.assertIsInstance(gens[0], str)

        lls = backend.loglikelihood([{"context": "Q:Word:2+3?", "continuation": "<ans>5</ans>"}])
        self.assertEqual(len(lls), 1)
        self.assertIsInstance(lls[0][0], float)
        self.assertIsInstance(lls[0][1], bool)

        with tempfile.TemporaryDirectory() as tmp:
            rep = run_paired_lm_eval_comparison(
                baseline_ckpt=ckpt,
                candidate_ckpt=ckpt,
                benchmark_jsonl=Path("aix_zero/benchmarks/gsm8k_pinned_sample.jsonl"),
                output_dir=Path(tmp),
                max_new_tokens=16,
                limit=2,
            )
            self.assertEqual(rep["lm_eval_harness_pinned_revision"], PINNED_LM_EVAL_HARNESS_REV)
            self.assertEqual(rep["assistance_track"], "neural_only")
            self.assertEqual(rep["baseline"]["total"], 2)
            self.assertEqual(rep["candidate"]["total"], 2)
            self.assertTrue((Path(tmp) / "lm_eval_paired_comparison.json").is_file())


if __name__ == "__main__":
    unittest.main()
