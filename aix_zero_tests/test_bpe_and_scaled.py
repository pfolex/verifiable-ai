import json
import tempfile
import unittest
from pathlib import Path

from aix_zero.bpe_tokenizer import AIXSubwordTokenizer, build_default_bpe_tokenizer
from aix_zero.scaled_pretraining import run_scaled_30m_pretraining
from aix_zero.tokenizer import build_v11_tokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]


class BpeAndScaledTests(unittest.TestCase):
    def test_bpe_tokenizer_roundtrip_and_compression_vs_v11(self) -> None:
        bpe = build_default_bpe_tokenizer(repo_root=REPO_ROOT, target_vocab_size=1024)
        v11 = build_v11_tokenizer()
        sample = "Janet's ducks lay 16 eggs per day. <think>16-3-4=9;9*2=18</think><ans>18</ans>"
        ids = bpe.encode(sample, add_bos=True, add_eos=True)
        self.assertEqual(bpe.decode(ids, skip_special=False), f"<bos>{sample}<eos>")
        v11_ids = v11.encode(sample, add_bos=True, add_eos=True)
        # BPE should compress English prose significantly better than 134-token v11
        self.assertLess(len(ids), len(v11_ids))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bpe.json"
            bpe.save(p)
            reloaded = AIXSubwordTokenizer.load(p)
            self.assertEqual(reloaded.vocab_sha256, bpe.vocab_sha256)

    def test_scaled_30m_bpe_pretraining_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_scaled_30m_pretraining(
                Path(tmp),
                steps=2,
                batch_limit=8,
                tokenizer_mode="bpe",
                include_subject_packs=True,
            )
            self.assertGreaterEqual(rep["physical_parameters"], 30_000_000)
            self.assertTrue(rep["reload_verified"])
            self.assertLess(rep["final_loss"], rep["initial_loss"])
            self.assertTrue((Path(tmp) / "bpe_tokenizer.json").is_file())


if __name__ == "__main__":
    unittest.main()
