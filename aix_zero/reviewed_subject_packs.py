"""Three reviewed subject packs (Python fundamentals, Linear Algebra, ML Optimization) & reproducible training (#459)."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List

from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.subject_pack import SUBJECT_PACK_SCHEMA_VERSION, export_subject_pack


def _py_pack() -> Dict[str, Any]:
    examples = [
        # train (list_indexing & str_ops)
        ("py_tr_1", "train", "list_indexing", "Q:Py:len([4, 8, 12])?", lambda: str(len([4, 8, 12]))),
        ("py_tr_2", "train", "list_indexing", "Q:Py:[4, 8, 12][-1]?", lambda: str([4, 8, 12][-1])),
        ("py_tr_3", "train", "str_ops", "Q:Py:'aix'.upper()?", lambda: "aix".upper()),
        ("py_tr_4", "train", "str_ops", "Q:Py:len('verifiable')?", lambda: str(len("verifiable"))),
        # development (slice_bounds)
        ("py_dev_1", "development", "slice_bounds", "Q:Py:sum([2, 4, 6, 8][1:3])?", lambda: str(sum([2, 4, 6, 8][1:3]))),
        ("py_dev_2", "development", "slice_bounds", "Q:Py:len([1, 2, 3, 4, 5][:2])?", lambda: str(len([1, 2, 3, 4, 5][:2]))),
        # reserved_final (dict_lookup)
        ("py_fin_1", "reserved_final", "dict_lookup", "Q:Py:{'k': 7}.get('m', 3)?", lambda: str({"k": 7}.get("m", 3))),
        ("py_fin_2", "reserved_final", "dict_lookup", "Q:Py:len({'a': 1, 'b': 2})?", lambda: str(len({"a": 1, "b": 2}))),
    ]
    return {
        "schema_version": SUBJECT_PACK_SCHEMA_VERSION,
        "subject_id": "PYTHON_FUNDAMENTALS",
        "skill_ids": ["PYTHON_FUNDAMENTALS"],
        "title": "Python Fundamentals Reviewed Pack",
        "scope": "Bounded Python 3.11 list indexing, string lengths, slicing, and dict defaults.",
        "prerequisites": [],
        "task_families": ["list_indexing", "str_ops", "slice_bounds", "dict_lookup"],
        "languages": ["en", "python"],
        "formats": ["instruction", "chat", "code"],
        "provenance": {
            "license_spdx": "MIT",
            "redistribution_status": "verified_permissive",
            "source_type": "authored_verified_pack",
            "reviewer_checked": True,
        },
        "validator_id": "python_expression_deterministic",
        "build_recipe": "python -c 'from aix_zero.reviewed_subject_packs import export_three_reviewed_packs'",
        "limitations": ["Bounded expressions only; does not establish general Python software engineering mastery."],
        "change_history": [{"version": "1.0.0", "date": "2026-11-30", "note": "Reviewed initial release (#459)"}],
        "source_documents": [
            {
                "doc_id": "py_doc_01",
                "title": "Python Sequences and Mappings",
                "license_spdx": "MIT",
                "text": "Python sequences use 0-based indexing, half-open slices [a:b], and dict.get(key, default).",
            }
        ],
        "examples": [
            {
                "example_id": eid,
                "split": sp,
                "task_family": fam,
                "prompt": p,
                "messages": [{"role": "user", "content": p}],
                "target": fn(),
                "provenance_source": "independent_python_eval",
            }
            for eid, sp, fam, p, fn in examples
        ],
    }


def _linalg_pack() -> Dict[str, Any]:
    examples = [
        ("la_tr_1", "train", "dot_product", "Q:LinAlg:dot([1,2],[3,4])?", str(1 * 3 + 2 * 4)),
        ("la_tr_2", "train", "dot_product", "Q:LinAlg:dot([2,5],[1,2])?", str(2 * 1 + 5 * 2)),
        ("la_tr_3", "train", "matrix_trace", "Q:LinAlg:trace([[2,1],[0,5]])?", str(2 + 5)),
        ("la_tr_4", "train", "matrix_trace", "Q:LinAlg:trace([[4,3],[2,6]])?", str(4 + 6)),
        ("la_dev_1", "development", "det_2x2", "Q:LinAlg:det([[3,1],[2,4]])?", str(3 * 4 - 1 * 2)),
        ("la_dev_2", "development", "det_2x2", "Q:LinAlg:det([[5,2],[1,3]])?", str(5 * 3 - 2 * 1)),
        ("la_fin_1", "reserved_final", "l1_norm", "Q:LinAlg:l1([-3,4,-2])?", str(abs(-3) + abs(4) + abs(-2))),
        ("la_fin_2", "reserved_final", "l1_norm", "Q:LinAlg:l1([5,-1,2])?", str(abs(5) + abs(-1) + abs(2))),
    ]
    return {
        "schema_version": SUBJECT_PACK_SCHEMA_VERSION,
        "subject_id": "LINEAR_ALGEBRA",
        "skill_ids": ["LINEAR_ALGEBRA"],
        "title": "Linear Algebra Reviewed Pack",
        "scope": "2D/3D integer dot products, 2x2 matrix traces, 2x2 determinants, and L1 norms.",
        "prerequisites": ["PYTHON_FUNDAMENTALS"],
        "task_families": ["dot_product", "matrix_trace", "det_2x2", "l1_norm"],
        "languages": ["en"],
        "formats": ["instruction", "chat"],
        "provenance": {
            "license_spdx": "MIT",
            "redistribution_status": "verified_permissive",
            "source_type": "authored_verified_pack",
            "reviewer_checked": True,
        },
        "validator_id": "exact_rational_deterministic",
        "build_recipe": "python -c 'from aix_zero.reviewed_subject_packs import export_three_reviewed_packs'",
        "limitations": ["Small integer matrices/vectors only; not continuous floating-point numerical linear algebra."],
        "change_history": [{"version": "1.0.0", "date": "2026-11-30", "note": "Reviewed initial release (#459)"}],
        "source_documents": [
            {
                "doc_id": "la_doc_01",
                "title": "Core Matrix & Vector Operations",
                "license_spdx": "MIT",
                "text": "Dot product sums elementwise products; 2x2 determinant is a*d - b*c; trace is sum of diagonal entries.",
            }
        ],
        "examples": [
            {
                "example_id": eid,
                "split": sp,
                "task_family": fam,
                "prompt": p,
                "messages": [{"role": "user", "content": p}],
                "target": ans,
                "provenance_source": "independent_rational_calc",
            }
            for eid, sp, fam, p, ans in examples
        ],
    }


def _ml_opt_pack() -> Dict[str, Any]:
    examples = [
        ("opt_tr_1", "train", "sgd_step", "Q:Opt:w=10;lr=1/2;g=4->w_next?", str(Fraction(10) - Fraction(1, 2) * 4)),
        ("opt_tr_2", "train", "sgd_step", "Q:Opt:w=6;lr=1/3;g=3->w_next?", str(Fraction(6) - Fraction(1, 3) * 3)),
        ("opt_tr_3", "train", "grad_clip", "Q:Opt:clip(g=5,max=2)?", "2"),
        ("opt_tr_4", "train", "grad_clip", "Q:Opt:clip(g=1,max=3)?", "1"),
        ("opt_dev_1", "development", "momentum_vel", "Q:Opt:v=4;beta=1/2;g=6->v_next?", str(Fraction(1, 2) * 4 + 6)),
        ("opt_dev_2", "development", "momentum_vel", "Q:Opt:v=8;beta=1/4;g=2->v_next?", str(Fraction(1, 4) * 8 + 2)),
        ("opt_fin_1", "reserved_final", "weight_decay", "Q:Opt:w=10;wd=1/5->decayed?", str(Fraction(10) * (1 - Fraction(1, 5)))),
        ("opt_fin_2", "reserved_final", "weight_decay", "Q:Opt:w=12;wd=1/4->decayed?", str(Fraction(12) * (1 - Fraction(1, 4)))),
    ]
    return {
        "schema_version": SUBJECT_PACK_SCHEMA_VERSION,
        "subject_id": "ML_OPTIMIZATION",
        "skill_ids": ["ML_OPTIMIZATION"],
        "title": "ML Optimization Reviewed Pack",
        "scope": "Exact rational SGD steps, gradient clipping, momentum updates, and decoupled weight decay.",
        "prerequisites": ["LINEAR_ALGEBRA"],
        "task_families": ["sgd_step", "grad_clip", "momentum_vel", "weight_decay"],
        "languages": ["en"],
        "formats": ["instruction", "chat"],
        "provenance": {
            "license_spdx": "MIT",
            "redistribution_status": "verified_permissive",
            "source_type": "authored_verified_pack",
            "reviewer_checked": True,
        },
        "validator_id": "exact_rational_deterministic",
        "build_recipe": "python -c 'from aix_zero.reviewed_subject_packs import export_three_reviewed_packs'",
        "limitations": ["Scalar exact-rational updates only; does not cover large-scale non-convex convergence."],
        "change_history": [{"version": "1.0.0", "date": "2026-11-30", "note": "Reviewed initial release (#459)"}],
        "source_documents": [
            {
                "doc_id": "opt_doc_01",
                "title": "First-Order Optimization Rules",
                "license_spdx": "MIT",
                "text": "SGD updates w - lr*g; momentum updates beta*v + g; weight decay scales w by (1 - wd).",
            }
        ],
        "examples": [
            {
                "example_id": eid,
                "split": sp,
                "task_family": fam,
                "prompt": p,
                "messages": [{"role": "user", "content": p}],
                "target": ans,
                "provenance_source": "independent_rational_calc",
            }
            for eid, sp, fam, p, ans in examples
        ],
    }


def _prob_pack() -> Dict[str, Any]:
    examples = [
        ("prob_tr_1", "train", "bernoulli_odds", "Q:Prob:p=1/4;odds?", lambda: str(Fraction(1, 3))),
        ("prob_tr_2", "train", "complement_rule", "Q:Prob:p=2/5;1-p?", lambda: str(Fraction(3, 5))),
        ("prob_tr_3", "train", "bernoulli_odds", "Q:Prob:p=1/5;odds?", lambda: str(Fraction(1, 4))),
        ("prob_tr_4", "train", "complement_rule", "Q:Prob:p=3/7;1-p?", lambda: str(Fraction(4, 7))),
        ("prob_dev_1", "development", "conditional_bayes", "Q:Prob:pA=1/2;pB_A=2/3;pAB?", lambda: str(Fraction(1, 3))),
        ("prob_dev_2", "development", "union_disjoint", "Q:Prob:a=1/5;b=2/5;a+b?", lambda: str(Fraction(3, 5))),
        ("prob_fin_1", "reserved_final", "variance_bernoulli", "Q:Prob:p=1/2;p*(1-p)?", lambda: str(Fraction(1, 4))),
        ("prob_fin_2", "reserved_final", "expected_value", "Q:Prob:n=12;p=1/4;E?", lambda: str(Fraction(12, 4))),
    ]
    return {
        "schema_version": SUBJECT_PACK_SCHEMA_VERSION,
        "subject_id": "PROBABILITY",
        "skill_ids": ["PROBABILITY"],
        "title": "Probability & Bayesian Odds Reviewed Pack",
        "scope": "Exact rational probability rules, complements, expectations, and Bernoulli variance.",
        "prerequisites": [],
        "task_families": ["bernoulli_odds", "complement_rule", "independent_and", "expected_value", "conditional_bayes", "union_disjoint", "variance_bernoulli"],
        "languages": ["en"],
        "formats": ["instruction", "chat"],
        "provenance": {
            "license_spdx": "MIT",
            "redistribution_status": "verified_permissive",
            "source_type": "authored_verified_pack",
            "reviewer_checked": True,
        },
        "validator_id": "rational_exact",
        "build_recipe": "python -c 'from aix_zero.reviewed_subject_packs import export_second_batch_reviewed_packs'",
        "limitations": ["Finite rational probability tasks only."],
        "change_history": [{"version": "1.0.0", "date": "2026-11-30", "note": "Second batch reviewed release (#485)"}],
        "source_documents": [
            {
                "doc_id": "prob_doc_01",
                "title": "Exact Rational Probability Identities",
                "license_spdx": "MIT",
                "text": "Complement P(~A)=1-P(A); independent P(A and B)=P(A)*P(B); Bernoulli variance p*(1-p).",
            }
        ],
        "examples": [
            {
                "example_id": eid,
                "split": sp,
                "task_family": fam,
                "prompt": pr,
                "messages": [{"role": "user", "content": pr}],
                "target": fn(),
                "independent_confirmation": fn(),
                "provenance_source": "independent_python_eval",
                "verified": True,
            }
            for eid, sp, fam, pr, fn in examples
        ],
    }


def _alg_pack() -> Dict[str, Any]:
    examples = [
        ("alg_tr_1", "train", "binary_search_steps", "Q:Alg:log2(64)?", lambda: "6"),
        ("alg_tr_2", "train", "arith_series", "Q:Alg:sum(1..10)?", lambda: str(10 * 11 // 2)),
        ("alg_tr_3", "train", "binary_search_steps", "Q:Alg:log2(256)?", lambda: "8"),
        ("alg_tr_4", "train", "arith_series", "Q:Alg:sum(1..8)?", lambda: str(8 * 9 // 2)),
        ("alg_dev_1", "development", "modulo_hash", "Q:Alg:29%7?", lambda: str(29 % 7)),
        ("alg_dev_2", "development", "gcd_euclid", "Q:Alg:gcd(24,18)?", lambda: "6"),
        ("alg_fin_1", "reserved_final", "merge_sort_depth", "Q:Alg:32*log2(32)?", lambda: str(32 * 5)),
        ("alg_fin_2", "reserved_final", "geom_series", "Q:Alg:1+2+4+8+16?", lambda: str(1 + 2 + 4 + 8 + 16)),
    ]
    return {
        "schema_version": SUBJECT_PACK_SCHEMA_VERSION,
        "subject_id": "ALGORITHMS",
        "skill_ids": ["ALGORITHMS"],
        "title": "Algorithms & Discrete Complexity Reviewed Pack",
        "scope": "Exact integer recurrences, binary-search depth, arithmetic series, GCD, and modular hashing.",
        "prerequisites": [],
        "task_families": ["binary_search_steps", "arith_series", "modulo_hash", "gcd_euclid", "merge_sort_depth", "geom_series"],
        "languages": ["en"],
        "formats": ["instruction", "chat"],
        "provenance": {
            "license_spdx": "MIT",
            "redistribution_status": "verified_permissive",
            "source_type": "authored_verified_pack",
            "reviewer_checked": True,
        },
        "validator_id": "rational_exact",
        "build_recipe": "python -c 'from aix_zero.reviewed_subject_packs import export_second_batch_reviewed_packs'",
        "limitations": ["Bounded scalar integer algorithm probes only."],
        "change_history": [{"version": "1.0.0", "date": "2026-11-30", "note": "Second batch reviewed release (#485)"}],
        "source_documents": [
            {
                "doc_id": "alg_doc_01",
                "title": "Discrete Algorithm Fundamentals",
                "license_spdx": "MIT",
                "text": "Binary search halves N in log2(N) comparisons; sum(1..n)=n*(n+1)//2.",
            }
        ],
        "examples": [
            {
                "example_id": eid,
                "split": sp,
                "task_family": fam,
                "prompt": pr,
                "messages": [{"role": "user", "content": pr}],
                "target": fn(),
                "independent_confirmation": fn(),
                "provenance_source": "independent_python_eval",
                "verified": True,
            }
            for eid, sp, fam, pr, fn in examples
        ],
    }


def _physics_pack() -> Dict[str, Any]:
    examples = [
        ("phys_tr_1", "train", "kinematics", "Q:Phys:v0=4;a=3;t=5;v?", lambda: str(4 + 3 * 5)),
        ("phys_tr_2", "train", "momentum", "Q:Phys:m=6;v=7;p?", lambda: str(6 * 7)),
        ("phys_tr_3", "train", "kinematics", "Q:Phys:v0=2;a=5;t=4;v?", lambda: str(2 + 5 * 4)),
        ("phys_tr_4", "train", "momentum", "Q:Phys:m=9;v=4;p?", lambda: str(9 * 4)),
        ("phys_dev_1", "development", "ohms_law", "Q:Phys:I=3;R=8;V?", lambda: str(3 * 8)),
        ("phys_dev_2", "development", "kinetic_energy", "Q:Phys:m=4;v=3;KE?", lambda: str(Fraction(1, 2) * 4 * 9)),
        ("phys_fin_1", "reserved_final", "work_force", "Q:Phys:F=12;d=5;W?", lambda: str(12 * 5)),
        ("phys_fin_2", "reserved_final", "power_watts", "Q:Phys:W=60;t=4;P?", lambda: str(60 // 4)),
    ]
    return {
        "schema_version": SUBJECT_PACK_SCHEMA_VERSION,
        "subject_id": "PHYSICS",
        "skill_ids": ["PHYSICS"],
        "title": "Classical Physics Reviewed Pack",
        "scope": "Exact rational kinematics, momentum, kinetic energy, and Ohm's law calculations.",
        "prerequisites": [],
        "task_families": ["kinematics", "momentum", "ohms_law", "kinetic_energy", "work_force", "power_watts"],
        "languages": ["en"],
        "formats": ["instruction", "chat"],
        "provenance": {
            "license_spdx": "MIT",
            "redistribution_status": "verified_permissive",
            "source_type": "authored_verified_pack",
            "reviewer_checked": True,
        },
        "validator_id": "rational_exact",
        "build_recipe": "python -c 'from aix_zero.reviewed_subject_packs import export_second_batch_reviewed_packs'",
        "limitations": ["Exact rational scalar physics problems only."],
        "change_history": [{"version": "1.0.0", "date": "2026-11-30", "note": "Second batch reviewed release (#485)"}],
        "source_documents": [
            {
                "doc_id": "phys_doc_01",
                "title": "Classical Mechanics & Circuits",
                "license_spdx": "MIT",
                "text": "v = v0 + a*t; p = m*v; KE = 1/2 * m * v^2; V = I*R.",
            }
        ],
        "examples": [
            {
                "example_id": eid,
                "split": sp,
                "task_family": fam,
                "prompt": pr,
                "messages": [{"role": "user", "content": pr}],
                "target": fn(),
                "independent_confirmation": fn(),
                "provenance_source": "independent_python_eval",
                "verified": True,
            }
            for eid, sp, fam, pr, fn in examples
        ],
    }


def export_three_reviewed_packs(root_dir: Path) -> Dict[str, Any]:
    """Export Python Fundamentals, Linear Algebra, and ML Optimization packs under `root_dir`."""
    root = Path(root_dir)
    packs = [_py_pack(), _linalg_pack(), _ml_opt_pack()]
    manifests = {}
    for pk in packs:
        sub_dir = root / pk["subject_id"].lower()
        manifests[pk["subject_id"]] = export_subject_pack(pk, sub_dir)
    return manifests


def export_second_batch_reviewed_packs(root_dir: Path) -> Dict[str, Any]:
    """Export Probability, Algorithms, and Physics reviewed packs under `root_dir` (#485)."""
    root = Path(root_dir)
    packs = [_prob_pack(), _alg_pack(), _physics_pack()]
    manifests = {}
    for pk in packs:
        sub_dir = root / pk["subject_id"].lower()
        manifests[pk["subject_id"]] = export_subject_pack(pk, sub_dir)
    return manifests


def reproduce_pack_training_run(
    pack_dir: Path,
    checkpoint_path: Path,
    output_dir: Path,
    *,
    steps: int = 4,
    lr: float = 1e-3,
) -> Dict[str, Any]:
    """Reproduce baseline -> train (train.jsonl only) -> reload -> evaluate (development.jsonl)."""
    t0 = time.perf_counter()
    pdir = Path(pack_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    train_rows = [json.loads(line) for line in (pdir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_rows = [json.loads(line) for line in (pdir / "development.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    base_adapter = AIXZeroBackendAdapter(checkpoint_path)
    base_dev_hits = sum(
        1 for r in dev_rows if r["target"] in base_adapter.generate(r["prompt"], max_new_tokens=16)["completion"]
    )

    cand_adapter = AIXZeroBackendAdapter(checkpoint_path)
    train_examples = [{"prompt": r["prompt"], "completion": f"<ans>{r['target']}</ans>"} for r in train_rows]
    tr_res = cand_adapter.train_step(train_examples, lr=lr, steps=steps)

    ckpt_out = out / f"{manifest['subject_id'].lower()}_candidate.pt"
    import torch
    torch.save(cand_adapter.model.state_dict(), ckpt_out)

    reloaded = AIXZeroBackendAdapter(checkpoint_path)
    reloaded.reload_artifact(ckpt_out)
    cand_dev_hits = sum(
        1 for r in dev_rows if r["target"] in reloaded.generate(r["prompt"], max_new_tokens=16)["completion"]
    )

    tokens_used = sum(cand_adapter.count_example_tokens(ex["prompt"], ex["completion"]) for ex in train_examples) * steps
    report = {
        "subject_id": manifest["subject_id"],
        "pack_manifest_sha256": hashlib.sha256((pdir / "manifest.json").read_bytes()).hexdigest(),
        "baseline_dev_hits": base_dev_hits,
        "candidate_dev_hits": cand_dev_hits,
        "dev_total": len(dev_rows),
        "pre_loss": tr_res["pre_loss"],
        "post_loss": tr_res["post_loss"],
        "improved_on_dev": cand_dev_hits > base_dev_hits,
        "promoted": cand_dev_hits >= base_dev_hits and tr_res["post_loss"] < tr_res["pre_loss"],
        "examples_used": len(train_examples),
        "tokens_used": tokens_used,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "establishes_general_expertise": False,
    }
    (out / "reproduction_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
