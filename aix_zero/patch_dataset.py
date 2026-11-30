"""Versioned, MIT-licensed dataset of verified AI engineering patches (#269)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from aix_zero.data_provenance import make_provenance_catalog, validate_provenance_catalog
from aix_zero.swe_three_arm_benchmark import (
    ALLOWED_LICENSES,
    evaluate_patch_in_disposable_git_worktree,
)


PATCH_DATASET_VERSION = "1.0.0"
PINNED_SOURCE_REVISION = "c4a0391"


def build_licensed_patch_tasks() -> List[Dict[str, Any]]:
    """Return bounded MIT-licensed repository patch tasks split by problem family."""
    return [
        {
            "task_id": "PATCH_TRAIN_LOSS_CLAMP_01",
            "family": "training_correctness",
            "split": "train",
            "license": "MIT",
            "source_revision": PINNED_SOURCE_REVISION,
            "allowed_target_files": ["pkg/loss_utils.py"],
            "initial_files": {
                "pkg/loss_utils.py": (
                    "def safe_mean_loss(losses: list[float]) -> float:\n"
                    "    if not losses:\n"
                    "        return 1.0\n"
                    "    return sum(losses) / len(losses)\n"
                )
            },
            "issue_description": "safe_mean_loss([]) should return 0.0 instead of 1.0.",
            "pinned_external_test_code": (
                "import unittest\n"
                "from pkg.loss_utils import safe_mean_loss\n\n"
                "class TestLoss(unittest.TestCase):\n"
                "    def test_empty(self):\n"
                "        self.assertEqual(safe_mean_loss([]), 0.0)\n"
                "    def test_non_empty(self):\n"
                "        self.assertAlmostEqual(safe_mean_loss([1.0, 3.0]), 2.0)\n"
            ),
            "expected_test_count": 2,
            "passing_diff": (
                "--- a/pkg/loss_utils.py\n"
                "+++ b/pkg/loss_utils.py\n"
                "@@ -1,4 +1,4 @@\n"
                " def safe_mean_loss(losses: list[float]) -> float:\n"
                "     if not losses:\n"
                "-        return 1.0\n"
                "+        return 0.0\n"
                "     return sum(losses) / len(losses)\n"
            ),
            "failing_diff": (
                "--- a/pkg/loss_utils.py\n"
                "+++ b/pkg/loss_utils.py\n"
                "@@ -1,4 +1,4 @@\n"
                " def safe_mean_loss(losses: list[float]) -> float:\n"
                "     if not losses:\n"
                "-        return 1.0\n"
                "+        return -1.0\n"
                "     return sum(losses) / len(losses)\n"
            ),
        },
        {
            "task_id": "PATCH_ROUTE_PREFIX_BUCKET_02",
            "family": "expert_routing",
            "split": "validation",
            "license": "MIT",
            "source_revision": PINNED_SOURCE_REVISION,
            "allowed_target_files": ["pkg/router_utils.py"],
            "initial_files": {
                "pkg/router_utils.py": (
                    "def select_bucket(prefix: str) -> int:\n"
                    "    return len(prefix.strip())\n"
                )
            },
            "issue_description": "select_bucket must preserve trailing whitespace in prefix length.",
            "pinned_external_test_code": (
                "import unittest\n"
                "from pkg.router_utils import select_bucket\n\n"
                "class TestRouter(unittest.TestCase):\n"
                "    def test_preserves_space(self):\n"
                "        self.assertEqual(select_bucket('Q:Math: '), 8)\n"
                "    def test_plain(self):\n"
                "        self.assertEqual(select_bucket('Q:Math:'), 7)\n"
            ),
            "expected_test_count": 2,
            "passing_diff": (
                "--- a/pkg/router_utils.py\n"
                "+++ b/pkg/router_utils.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def select_bucket(prefix: str) -> int:\n"
                "-    return len(prefix.strip())\n"
                "+    return len(prefix)\n"
            ),
            "failing_diff": (
                "--- a/pkg/router_utils.py\n"
                "+++ b/pkg/router_utils.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def select_bucket(prefix: str) -> int:\n"
                "-    return len(prefix.strip())\n"
                "+    return 0\n"
            ),
        },
        {
            "task_id": "PATCH_CKPT_DTYPE_GUARD_03",
            "family": "checkpoint_compatibility",
            "split": "final_eval",
            "license": "MIT",
            "source_revision": PINNED_SOURCE_REVISION,
            "allowed_target_files": ["pkg/ckpt_guard.py"],
            "initial_files": {
                "pkg/ckpt_guard.py": (
                    "def check_schema(meta: dict) -> bool:\n"
                    "    return meta.get('version', 0) >= 0\n"
                )
            },
            "issue_description": "check_schema must require version >= 1.",
            "pinned_external_test_code": (
                "import unittest\n"
                "from pkg.ckpt_guard import check_schema\n\n"
                "class TestCkpt(unittest.TestCase):\n"
                "    def test_rejects_zero(self):\n"
                "        self.assertFalse(check_schema({'version': 0}))\n"
                "    def test_accepts_one(self):\n"
                "        self.assertTrue(check_schema({'version': 1}))\n"
            ),
            "expected_test_count": 2,
            "passing_diff": (
                "--- a/pkg/ckpt_guard.py\n"
                "+++ b/pkg/ckpt_guard.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def check_schema(meta: dict) -> bool:\n"
                "-    return meta.get('version', 0) >= 0\n"
                "+    return meta.get('version', 0) >= 1\n"
            ),
            "failing_diff": (
                "--- a/pkg/ckpt_guard.py\n"
                "+++ b/pkg/ckpt_guard.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def check_schema(meta: dict) -> bool:\n"
                "-    return meta.get('version', 0) >= 0\n"
                "+    return False\n"
            ),
        },
        {
            "task_id": "PATCH_PERF_CACHE_CAP_04",
            "family": "performance",
            "split": "final_eval",
            "license": "MIT",
            "source_revision": PINNED_SOURCE_REVISION,
            "allowed_target_files": ["pkg/cache_utils.py"],
            "initial_files": {
                "pkg/cache_utils.py": (
                    "def bounded_capacity(cap: int) -> int:\n"
                    "    return cap\n"
                )
            },
            "issue_description": "bounded_capacity must clamp negative or zero capacity to 1.",
            "pinned_external_test_code": (
                "import unittest\n"
                "from pkg.cache_utils import bounded_capacity\n\n"
                "class TestCache(unittest.TestCase):\n"
                "    def test_clamps_non_positive(self):\n"
                "        self.assertEqual(bounded_capacity(0), 1)\n"
                "        self.assertEqual(bounded_capacity(-5), 1)\n"
                "    def test_positive(self):\n"
                "        self.assertEqual(bounded_capacity(8), 8)\n"
            ),
            "expected_test_count": 2,
            "passing_diff": (
                "--- a/pkg/cache_utils.py\n"
                "+++ b/pkg/cache_utils.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def bounded_capacity(cap: int) -> int:\n"
                "-    return cap\n"
                "+    return max(1, cap)\n"
            ),
            "failing_diff": (
                "--- a/pkg/cache_utils.py\n"
                "+++ b/pkg/cache_utils.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def bounded_capacity(cap: int) -> int:\n"
                "-    return cap\n"
                "+    return min(1, cap)\n"
            ),
        },
    ]


def audit_and_export_patch_dataset(output_dir: Path, *, verify_samples: bool = True) -> Dict[str, Any]:
    """Audit family-split hygiene, license provenance, and export versioned dataset files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = build_licensed_patch_tasks()

    families_by_split: Dict[str, set[str]] = {"train": set(), "validation": set(), "final_eval": set()}
    seen_descriptions: set[str] = set()
    for t in tasks:
        if t["license"] not in ALLOWED_LICENSES:
            raise ValueError(f"Disallowed license on {t['task_id']}: {t['license']}")
        desc = t["issue_description"].strip().lower()
        if desc in seen_descriptions:
            raise ValueError(f"Semantic duplicate task description: {t['task_id']}")
        seen_descriptions.add(desc)
        families_by_split[t["split"]].add(t["family"])

    for s1, s2 in (("train", "validation"), ("train", "final_eval"), ("validation", "final_eval")):
        overlap = families_by_split[s1] & families_by_split[s2]
        if overlap:
            raise ValueError(f"Problem family overlap between {s1} and {s2}: {overlap}")

    train_val = [t for t in tasks if t["split"] in ("train", "validation")]
    final_eval = [t for t in tasks if t["split"] == "final_eval"]

    tv_path = out / "patch_dataset_train_val.jsonl"
    fe_path = out / "patch_dataset_final_eval.jsonl"
    tv_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in train_val), encoding="utf-8")
    fe_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in final_eval), encoding="utf-8")

    prov = make_provenance_catalog(
        [
            {
                "dataset_id": "aix_verified_engineering_patches",
                "version": PATCH_DATASET_VERSION,
                "source_type": "committed_research_capsule",
                "generator_or_origin": f"https://github.com/pfolex/verifiable-ai@{PINNED_SOURCE_REVISION}",
                "license_spdx": "MIT",
                "redistribution_status": "verified_permissive",
                "contains_personal_data": False,
                "depends_on_restricted_teacher_output": False,
                "public_volunteer_eligible": True,
                "sha256": hashlib.sha256(tv_path.read_bytes() + fe_path.read_bytes()).hexdigest(),
                "notes": "Disjoint problem-family splits (train/validation vs final_eval) with passing and failing patches.",
            }
        ]
    )
    validate_provenance_catalog(prov)

    sample_verification = None
    if verify_samples:
        sample_task = train_val[0]
        pass_res = evaluate_patch_in_disposable_git_worktree(sample_task, sample_task["passing_diff"])
        fail_res = evaluate_patch_in_disposable_git_worktree(sample_task, sample_task["failing_diff"])
        sample_verification = {
            "task_id": sample_task["task_id"],
            "passing_verified": bool(pass_res["verified_pass"]),
            "failing_verified": bool(fail_res["verified_pass"]),
        }

    manifest = {
        "schema_version": PATCH_DATASET_VERSION,
        "source_revision": PINNED_SOURCE_REVISION,
        "total_tasks": len(tasks),
        "train_val_count": len(train_val),
        "final_eval_count": len(final_eval),
        "train_val_file": str(tv_path),
        "final_eval_file": str(fe_path),
        "families_by_split": {k: sorted(v) for k, v in families_by_split.items()},
        "semantic_duplicates": 0,
        "provenance_catalog": prov,
        "sample_verification": sample_verification,
    }
    (out / "patch_dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
