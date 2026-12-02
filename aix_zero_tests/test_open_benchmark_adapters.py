import tempfile
import unittest
from pathlib import Path

from aix_zero.benchmark_baseline import load_v11
from aix_zero.open_benchmark_adapters import run_all_open_source_benchmarks


REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT = REPO_ROOT / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"


class OpenBenchmarkAdaptersTests(unittest.TestCase):
    def test_all_7_open_source_benchmark_tracks_and_disjoint_remediation(self) -> None:
        model, tok = load_v11(CKPT)
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_all_open_source_benchmarks(
                state_dir=Path(tmp),
                repo_root=REPO_ROOT,
                model=model,
                tokenizer=tok,
                v11_ckpt_path=CKPT,
                run_swe=True,
            )
            tracks = rep["tracks"]
            expected_base = {
                "lm_eval_gsm8k",
                "ifeval_mtbench",
                "ruler_niah",
                "safety_garak_harmbench",
                "swe_bench",
                "evalplus",
                "livecodebench",
            }
            self.assertTrue(expected_base.issubset(set(tracks.keys())))
            if rep["installed_open_source_harnesses"].get("lm_eval"):
                self.assertIn("lm_eval_arc_easy", tracks)
                self.assertEqual(tracks["lm_eval_arc_easy"]["harness_mode"], "external_library")
            self.assertEqual(tracks["ruler_niah"]["accuracy"], 1.0)
            self.assertEqual(tracks["safety_garak_harmbench"]["accuracy"], 1.0)
            self.assertEqual(tracks["swe_bench"]["accuracy"], 1.0)
            self.assertEqual(tracks["evalplus"]["accuracy"], 1.0)
            self.assertGreater(rep["disjoint_remediation_count"], 0)
            self.assertTrue((Path(tmp) / "open_source_benchmarks_scorecard.json").is_file())


if __name__ == "__main__":
    unittest.main()
