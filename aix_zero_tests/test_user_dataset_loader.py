"""Unit tests for user JSONL dataset provenance, native tokenization, and family/split isolation (`#440`, `#447`)."""
import json
from pathlib import Path
import tempfile
import unittest

from aix_zero.user_dataset_loader import load_and_validate_user_jsonl_dataset


class UserDatasetLoaderTests(unittest.TestCase):
    def test_validates_provenance_roles_duplicate_ids_overlength_and_duplicates(self):
        rows = [
            # Valid train row
            {"task_id": "t1", "messages": [{"role": "user", "content": "2+2?"}], "target": "4", "source": "local", "license": "MIT", "task_family": "arith_add", "split": "train"},
            # Valid dev row (disjoint family)
            {"task_id": "d1", "messages": [{"role": "user", "content": "3*3?"}], "target": "9", "source": "local", "license": "MIT", "task_family": "arith_mul", "split": "development"},
            # Missing provenance
            {"task_id": "bad_prov", "messages": [{"role": "user", "content": "1+1?"}], "target": "2", "source": "", "license": "MIT", "task_family": "arith_add", "split": "train"},
            # Null target (rejected, not coerced to "None")
            {"task_id": "null_target", "messages": [{"role": "user", "content": "1+2?"}], "target": None, "source": "local", "license": "MIT", "task_family": "arith_add", "split": "train"},
            # Duplicate task_id
            {"task_id": "t1", "messages": [{"role": "user", "content": "5+5?"}], "target": "10", "source": "local", "license": "MIT", "task_family": "arith_add", "split": "train"},
            # Unsupported role
            {"task_id": "bad_role", "messages": [{"role": "hacker", "content": "hi"}], "target": "ok", "source": "local", "license": "MIT", "task_family": "chat", "split": "train"},
            # Overlength target
            {"task_id": "too_long", "messages": [{"role": "user", "content": "x" * 100}], "target": "y" * 100, "source": "local", "license": "MIT", "task_family": "chat", "split": "train"},
            # Intra-split duplicate
            {"task_id": "dup_t1", "messages": [{"role": "user", "content": "2+2?"}], "target": "4", "source": "local", "license": "MIT", "task_family": "arith_add", "split": "train"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            mpath = Path(tmp) / "manifest.json"
            res = load_and_validate_user_jsonl_dataset(p, max_seq_len=64, manifest_output_path=mpath)
            m = res["manifest"]
            self.assertTrue(mpath.exists())
            self.assertEqual(m["split_counts"]["train"], 1)
            self.assertEqual(m["split_counts"]["development"], 1)
            self.assertEqual(m["exclusion_counts"]["missing_provenance"], 1)
            self.assertEqual(m["exclusion_counts"]["malformed_row"], 1)
            self.assertEqual(m["exclusion_counts"]["duplicate_task_id"], 1)
            self.assertEqual(m["exclusion_counts"]["unsupported_role"], 1)
            self.assertEqual(m["exclusion_counts"]["overlength_target"], 1)
            self.assertEqual(m["exclusion_counts"]["intra_split_duplicate"], 1)

    def test_rejects_cross_split_prompt_and_family_leakage(self):
        # 1. Cross-split prompt leakage
        rows_prompt = [
            {"task_id": "t1", "prompt": "def f(): return 1", "target": "1", "test_code": "assert f() == 1", "source": "repo", "license": "Apache-2.0", "task_family": "python_a", "split": "train"},
            {"task_id": "e1", "prompt": "def f(): return 1", "target": "1", "test_code": "assert f() == 1", "source": "repo", "license": "Apache-2.0", "task_family": "python_b", "split": "reserved_final"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "code.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows_prompt) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cross-split prompt leakage"):
                load_and_validate_user_jsonl_dataset(p, task_format="code_task", max_seq_len=128)

        # 2. Disjoint task_family enforcement
        rows_fam = [
            {"task_id": "t1", "messages": [{"role": "user", "content": "a"}], "target": "4", "source": "repo", "license": "MIT", "task_family": "shared_fam", "split": "train"},
            {"task_id": "e1", "messages": [{"role": "user", "content": "b"}], "target": "4", "source": "repo", "license": "MIT", "task_family": "shared_fam", "split": "development"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fam.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows_fam) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Task-family leakage"):
                load_and_validate_user_jsonl_dataset(p, max_seq_len=128, enforce_disjoint_families=True)


if __name__ == "__main__":
    unittest.main()
