"""Unit and CLI tests for 4-domain SME expertise packs (#599, #600)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aix_zero.domain_expertise_packs import (
    DOMAIN_NAMES,
    _ast_expr_equal,
    build_domain_expertise_rows,
    seed_domain_expertise_shards,
)
from aix_zero.sme_shard_retriever import SMEShardRetriever


class DomainExpertisePacksTests(unittest.TestCase):
    def test_disjoint_train_and_heldout_splits(self) -> None:
        train_rows = build_domain_expertise_rows("train", count=40, seed=101)
        eval_rows = build_domain_expertise_rows("heldout_eval", count=40, seed=7777)
        self.assertEqual({r["domain"] for r in train_rows}, set(DOMAIN_NAMES))
        self.assertEqual({r["domain"] for r in eval_rows}, set(DOMAIN_NAMES))
        heldout_tags = ("alpha", "omega", "delta", "kappa", "sigma", "gamma")
        train_text = " ".join(r["prompt"] + " " + r["completion"] for r in train_rows)
        for tag in heldout_tags:
            self.assertNotIn(f"={tag}", train_text)
            self.assertNotIn(f"{tag}+", train_text)
            self.assertNotIn(f"{tag}-", train_text)

    def test_seed_domain_expertise_shards_and_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "domain_shards.sqlite3"
            inserted = seed_domain_expertise_shards(db_path)
            self.assertEqual(inserted, 7)
            store = SMEShardRetriever(db_path)
            hits = store.query("Newton Second Law Force mass", top_k=2)
            self.assertGreaterEqual(len(hits), 1)
            self.assertTrue(any("F = m * a" in h["body"] for h in hits))

    def test_ast_expr_equal(self) -> None:
        self.assertTrue(_ast_expr_equal("alpha+5", "alpha + 5"))
        self.assertFalse(_ast_expr_equal("alpha-5", "alpha+5"))
        self.assertFalse(_ast_expr_equal("def bad(", "alpha+5"))

    def test_domain_expertise_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dom"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aix_zero.aix_ctl",
                    "domain-expertise",
                    "--tier",
                    "8m",
                    "--steps",
                    "2",
                    "--batch-size",
                    "4",
                    "--train-count",
                    "24",
                    "--eval-count",
                    "12",
                    "--rerank-k",
                    "2",
                    "--output-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rep = json.loads(proc.stdout)
            self.assertEqual(rep["steps"], 2)
            self.assertEqual(set(rep["eval_after_alu"]["per_domain"].keys()), set(DOMAIN_NAMES))
            self.assertIsNotNone(rep["eval_after_rerank"])
            self.assertTrue(Path(rep["checkpoint_path"]).exists())


if __name__ == "__main__":
    unittest.main()
