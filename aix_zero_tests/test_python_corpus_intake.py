import tempfile
import unittest
from pathlib import Path

from aix_zero.python_corpus_intake import (
    load_permissive_python_train_rows,
    load_verified_patch_replay_rows,
    record_verified_patch_replay,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class PythonCorpusIntakeTests(unittest.TestCase):
    def test_workspace_ast_python_rows_and_patch_replay(self) -> None:
        rows = load_permissive_python_train_rows(REPO_ROOT, mbpp_limit=0, workspace_limit=8)
        self.assertGreater(len(rows), 0)
        for r in rows:
            self.assertIn("Q:PyRepo:", r["prompt"])
            self.assertIn("```", r["completion"])

        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp)
            rp = record_verified_patch_replay(sd, task_id="T1", prompt="fix bug", verified_diff="--- a/x.py\n+++ b/x.py\n")
            record_verified_patch_replay(sd, task_id="T1", prompt="fix bug", verified_diff="--- a/x.py\n+++ b/x.py\n")
            self.assertTrue(rp.is_file())
            loaded = load_verified_patch_replay_rows(sd, limit=10)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["source"], "verified_patch_replay")


if __name__ == "__main__":
    unittest.main()
