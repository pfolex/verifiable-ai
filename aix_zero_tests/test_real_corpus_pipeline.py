import json
import tempfile
import unittest
from pathlib import Path

from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.real_corpus_pipeline import (
    _normalize_to_aix_row,
    decontaminate_rows,
    populate_real_sme_shards,
    upgrade_bpe_tokenizer_8k,
)


class RealCorpusPipelineTests(unittest.TestCase):
    def test_normalization_decontamination_and_8k_bpe_sme(self) -> None:
        r1 = _normalize_to_aix_row("What is 12 + 15?", "We compute 12 + 15 = 27. #### 27", "", "openai/gsm8k", "real_gsm8k_worked")
        r2 = _normalize_to_aix_row("Solve x^2 = 16 for x > 0.", "Taking positive root gives \\boxed{4}.", "", "open-r1/OpenR1-Math-220k", "real_math_r1")
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        assert r1 is not None and r2 is not None
        self.assertEqual(r1["gold"], "27")
        self.assertEqual(r2["gold"], "4")

        kept, removed = decontaminate_rows([r1, r2], [{"prompt": "What is 12 + 15?", "gold": "27"}])
        self.assertEqual(removed, 1)
        self.assertEqual(len(kept), 1)

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.jsonl"
            corpus.write_text("\n".join(json.dumps(r) for r in [r1, r2] * 10) + "\n", encoding="utf-8")
            tok_rep = upgrade_bpe_tokenizer_8k(corpus, Path(tmp) / "tok.json", target_vocab_size=512)
            self.assertGreaterEqual(tok_rep["vocab_size"], 100)
            tok = AIXSubwordTokenizer.load(Path(tmp) / "tok.json")
            # Verify split_digits=True kept digits atomic
            self.assertEqual(len(tok.encode("12345", add_bos=False, add_eos=False)), 5)
            sme_rep = populate_real_sme_shards(corpus, Path(tmp) / "sme.sqlite3", max_records=10)
            self.assertGreaterEqual(sme_rep["inserted"], 2)


if __name__ == "__main__":
    unittest.main()
