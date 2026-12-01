import json
import tempfile
import unittest
from pathlib import Path

from aix_zero.benchmark_baseline import load_v11
from aix_zero.cycle_benchmarks import run_cycle_benchmark_and_comparison
from aix_zero.sparse_cartridge_bank import SparseExpertCartridgeBank


REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT = REPO_ROOT / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"


class CycleBenchmarksTests(unittest.TestCase):
    def test_cycle_benchmark_and_comparison_history_deltas(self) -> None:
        model, tok = load_v11(CKPT)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bank = SparseExpertCartridgeBank(tmp_path / "bank")
            disc_items = [
                {
                    "prompt": "Q:TestDisc:num=4;den=6->ratio?",
                    "gold": "2/3",
                },
                {
                    "prompt": "Q:TestDisc:a=2;x=3;b=1->y?",
                    "gold": "7",
                },
            ]
            e1 = run_cycle_benchmark_and_comparison(
                state_dir=tmp_path,
                repo_root=REPO_ROOT,
                cycle_index=1,
                model=model,
                tokenizer=tok,
                bank=bank,
                v11_ckpt_path=CKPT,
                live_backbone_path=None,
                discovered_items=disc_items,
                arena_overall_accuracy=0.40,
                ai_coding_steps=0,
                include_swe=False,
            )
            self.assertEqual(e1["cycle_index"], 1)
            self.assertEqual(e1["metrics"]["gsm8k_512_tested"], 5)
            self.assertIsNone(e1["comparisons"]["vs_previous_cycle"])

            e2 = run_cycle_benchmark_and_comparison(
                state_dir=tmp_path,
                repo_root=REPO_ROOT,
                cycle_index=2,
                model=model,
                tokenizer=tok,
                bank=bank,
                v11_ckpt_path=CKPT,
                live_backbone_path=None,
                discovered_items=disc_items,
                arena_overall_accuracy=0.45,
                ai_coding_steps=0,
                include_swe=False,
            )
            self.assertEqual(e2["comparisons"]["vs_previous_cycle"], 1)
            self.assertAlmostEqual(e2["comparisons"]["delta_vs_previous"]["arena_overall_accuracy"], 0.05, places=4)
            hist = json.loads((tmp_path / "benchmark_comparison_history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(hist), 2)
            self.assertTrue((tmp_path / "aix_vs_llms_comparison_report.json").is_file())
            self.assertTrue((tmp_path / "aix_vs_llms_comparison_report.md").is_file())


if __name__ == "__main__":
    unittest.main()
