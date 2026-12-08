"""Unit and CLI tests for the 80-skill Multi-Domain Expertise Atlas (#605, #606)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aix_zero.expertise_atlas import (
    ALL_ATLAS_SKILLS,
    DISCIPLINES,
    build_expertise_atlas_rows,
    seed_expertise_atlas_shards,
)
from aix_zero.sme_shard_retriever import SMEShardRetriever, route_query_to_bins


class ExpertiseAtlasTests(unittest.TestCase):
    def test_eighty_skills_and_disjoint_splits(self) -> None:
        self.assertEqual(len(DISCIPLINES), 8)
        self.assertEqual(len(ALL_ATLAS_SKILLS), 80)
        train_rows = build_expertise_atlas_rows("train", count=160, seed=202)
        eval_rows = build_expertise_atlas_rows("heldout_eval", count=80, seed=8888)
        self.assertEqual({(r["discipline"], r["skill"]) for r in eval_rows}, set(ALL_ATLAS_SKILLS))
        train_text = " ".join(r["prompt"] + " " + r["completion"] for r in train_rows)
        for tag in ("alpha", "omega", "delta", "kappa", "sigma", "gamma", "zeta", "theta", "lambda", "tau"):
            self.assertNotIn(f"={tag}", train_text)
            self.assertNotIn(f'"{tag}"', train_text)

    def test_seed_eighty_atlas_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "atlas.sqlite3"
            inserted = seed_expertise_atlas_shards(db_path)
            self.assertEqual(inserted, 80)
            store = SMEShardRetriever(db_path)
            hits = store.query("physics_engineering newton_force", top_k=3)
            self.assertGreaterEqual(len(hits), 1)
            # #607: Bin-scoped routing isolates domain shards
            bins_py = route_query_to_bins("Fix python AST operator bug", store.list_shards())
            self.assertEqual(bins_py, ["atlas_code_ast"])
            routed_res = store.query_routed("Compute physics force from mass", top_k=3)
            self.assertEqual(routed_res["routed_bins"], ["atlas_physics_engineering"])
            self.assertTrue(all(h["shard_id"] == "atlas_physics_engineering" for h in routed_res["hits"]))

            # #614: Verify --routed-bins + --lora-bin-dir hot-swaps matching bin adapter in chat CLI
            from aix_zero.benchmark_baseline import load_v11
            from aix_zero.int4_quantization import BinLoRAAdapterBank, apply_int4_lora, extract_int4_lora_state
            base_m, _ = load_v11(Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors"))
            apply_int4_lora(base_m, group_size=32, rank=8, alpha=16.0)
            bank = BinLoRAAdapterBank()
            bank.register_bin("atlas_physics_engineering", extract_int4_lora_state(base_m))
            bin_dir = Path(tmp) / "lora_bins"
            bank.save_bin("atlas_physics_engineering", bin_dir / "atlas_physics_engineering.safetensors")
            proc_chat = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aix_zero.aix_ctl",
                    "chat",
                    "--prompt",
                    "Q:Physics: Compute force from mass?",
                    "--int4",
                    "--routed-bins",
                    "--lora-bin-dir",
                    str(bin_dir),
                    "--rag-db",
                    str(db_path),
                    "--max-new-tokens",
                    "12",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc_chat.returncode, 0, msg=proc_chat.stderr)
            chat_out = json.loads(proc_chat.stdout)
            self.assertEqual(chat_out["routed_bins"], ["atlas_physics_engineering"])
            self.assertEqual(chat_out["active_lora_bin"], "atlas_physics_engineering")

    def test_expertise_atlas_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "atlas"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aix_zero.aix_ctl",
                    "expertise-atlas",
                    "--tier",
                    "8m",
                    "--steps",
                    "2",
                    "--batch-size",
                    "4",
                    "--train-count",
                    "80",
                    "--eval-count",
                    "8",
                    "--output-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                timeout=150,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rep = json.loads(proc.stdout)
            self.assertEqual(rep["skills_count"], 80)
            self.assertEqual(set(rep["eval_after_alu"]["per_discipline"].keys()), set(DISCIPLINES))
            self.assertTrue(Path(rep["checkpoint_path"]).exists())


if __name__ == "__main__":
    unittest.main()
