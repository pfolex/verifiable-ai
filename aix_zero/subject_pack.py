"""Versioned Subject-Pack schema, strict validator, quarantine, and export (#458)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from aix_zero.skill_registry import normalize_skill_id_and_alias

SUBJECT_PACK_SCHEMA_VERSION = "1.0.0"
ALLOWED_PACK_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "CC-BY-4.0", "CC0-1.0"})
VALID_PACK_SPLITS = ("train", "development", "reserved_final")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def validate_subject_pack(pack: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly validate a subject pack and quarantine invalid provenance, duplicates,
    conflicting answers, or reserved-split leakage. Never grants automatic SME status.
    """
    required_meta = (
        "schema_version",
        "subject_id",
        "skill_ids",
        "title",
        "scope",
        "prerequisites",
        "task_families",
        "languages",
        "formats",
        "provenance",
        "validator_id",
        "build_recipe",
        "limitations",
        "change_history",
        "source_documents",
        "examples",
    )
    missing = [k for k in required_meta if k not in pack]
    if missing:
        raise ValueError(f"Subject pack missing required fields: {missing}")

    if str(pack["schema_version"]) != SUBJECT_PACK_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version {pack['schema_version']!r}")

    canon_subj, alias = normalize_skill_id_and_alias(str(pack["subject_id"]))
    if alias is not None:
        raise ValueError(f"Subject pack must use canonical subject_id (got alias {alias!r}; use {canon_subj!r})")

    prov = pack["provenance"]
    if not isinstance(prov, dict):
        raise ValueError("provenance must be an object")
    lic = str(prov.get("license_spdx", "")).strip()
    redist = str(prov.get("redistribution_status", "")).strip()
    if not lic or lic not in ALLOWED_PACK_LICENSES or redist != "verified_permissive":
        raise ValueError(
            f"Quarantined pack {canon_subj}: provenance requires verified_permissive license in {sorted(ALLOWED_PACK_LICENSES)}, got license={lic!r}, redistribution={redist!r}"
        )

    examples = pack["examples"]
    if not isinstance(examples, list) or not examples:
        raise ValueError("Subject pack must contain non-empty examples list")

    seen_ids: set[str] = set()
    prompt_answers: Dict[str, str] = {}
    split_prompts: Dict[str, set[str]] = {sp: set() for sp in VALID_PACK_SPLITS}
    split_families: Dict[str, set[str]] = {sp: set() for sp in VALID_PACK_SPLITS}
    quarantined: List[Dict[str, Any]] = []

    for idx, ex in enumerate(examples):
        ex_id = str(ex.get("example_id", "")).strip()
        sp = str(ex.get("split", "")).strip()
        fam = str(ex.get("task_family", "")).strip()
        prompt = str(ex.get("prompt", "")).strip()
        target = str(ex.get("target", "")).strip()
        ex_prov = str(ex.get("provenance_source", "")).strip()
        if not ex_id or not fam or not prompt or not target:
            raise ValueError(f"Example #{idx} missing example_id/task_family/prompt/target")
        if sp not in VALID_PACK_SPLITS:
            raise ValueError(f"Example {ex_id} has invalid split {sp!r}; expected {VALID_PACK_SPLITS}")
        if not ex_prov or ex_prov.lower() == "unknown":
            quarantined.append({"example_id": ex_id, "reason": "unknown_provenance"})
            continue
        if ex_id in seen_ids:
            raise ValueError(f"Duplicate example_id: {ex_id}")
        seen_ids.add(ex_id)

        norm_prompt = " ".join(prompt.split())
        if norm_prompt in prompt_answers and prompt_answers[norm_prompt] != target:
            raise ValueError(
                f"Conflicting answers for identical prompt {norm_prompt!r}: {prompt_answers[norm_prompt]!r} vs {target!r}"
            )
        prompt_answers[norm_prompt] = target
        split_prompts[sp].add(norm_prompt)
        split_families[sp].add(fam)

    if quarantined:
        raise ValueError(f"Quarantined examples due to unknown provenance: {quarantined}")

    # Enforce strict separation between train/development and reserved_final
    for public_sp in ("train", "development"):
        overlap_p = split_prompts[public_sp] & split_prompts["reserved_final"]
        if overlap_p:
            raise ValueError(f"Prompt overlap between {public_sp} and reserved_final: {sorted(overlap_p)[:3]}")
        overlap_f = split_families[public_sp] & split_families["reserved_final"]
        if overlap_f:
            raise ValueError(f"Task family overlap between {public_sp} and reserved_final: {sorted(overlap_f)}")

    return {
        "valid": True,
        "canonical_subject_id": canon_subj,
        "example_count": len(examples),
        "split_counts": {sp: len(split_prompts[sp]) for sp in VALID_PACK_SPLITS},
        "families_by_split": {sp: sorted(split_families[sp]) for sp in VALID_PACK_SPLITS},
        "learned_weights_included": False,
        "grants_automatic_sme_certification": False,
    }


def export_subject_pack(pack: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """Validate and export a subject pack into separated JSONL splits, manifest, and dataset card."""
    validation = validate_subject_pack(pack)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    docs_path = out / "source_documents.jsonl"
    docs_path.write_text(
        "".join(json.dumps(d, sort_keys=True) + "\n" for d in pack["source_documents"]),
        encoding="utf-8",
    )

    split_files: Dict[str, str] = {}
    split_sha256: Dict[str, str] = {}
    for sp in VALID_PACK_SPLITS:
        rows = [ex for ex in pack["examples"] if ex["split"] == sp]
        p = out / f"{sp}.jsonl"
        p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        split_files[sp] = p.name
        split_sha256[sp] = _sha256_bytes(p.read_bytes())

    manifest = {
        "schema_version": SUBJECT_PACK_SCHEMA_VERSION,
        "subject_id": validation["canonical_subject_id"],
        "skill_ids": list(pack["skill_ids"]),
        "title": pack["title"],
        "scope": pack["scope"],
        "prerequisites": list(pack["prerequisites"]),
        "task_families": list(pack["task_families"]),
        "languages": list(pack["languages"]),
        "formats": list(pack["formats"]),
        "provenance": pack["provenance"],
        "validator_id": pack["validator_id"],
        "build_recipe": pack["build_recipe"],
        "limitations": list(pack["limitations"]),
        "change_history": list(pack["change_history"]),
        "source_document_count": len(pack["source_documents"]),
        "example_counts": validation["split_counts"],
        "families_by_split": validation["families_by_split"],
        "split_files": split_files,
        "split_sha256": split_sha256,
        "source_documents_sha256": _sha256_bytes(docs_path.read_bytes()),
        "learned_weights_included": False,
        "grants_automatic_sme_certification": False,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    card = (
        f"# Subject Pack: {pack['title']} (`{validation['canonical_subject_id']}`)\n\n"
        f"- **Schema Version:** `{SUBJECT_PACK_SCHEMA_VERSION}`\n"
        f"- **License:** `{pack['provenance']['license_spdx']}` (`{pack['provenance']['redistribution_status']}`)\n"
        f"- **Scope:** {pack['scope']}\n"
        f"- **Counts:** train=`{validation['split_counts']['train']}`, "
        f"development=`{validation['split_counts']['development']}`, "
        f"reserved_final=`{validation['split_counts']['reserved_final']}`\n"
        f"- **Learned Weights Included:** `False` (examples only; valid pack does **not** grant SME status)\n"
        f"- **Limitations:** {'; '.join(pack['limitations'])}\n"
    )
    (out / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    return manifest


def build_python_fundamentals_sample_pack() -> Dict[str, Any]:
    """Build a small MIT-licensed example subject pack for Python fundamentals."""
    return {
        "schema_version": SUBJECT_PACK_SCHEMA_VERSION,
        "subject_id": "PYTHON_FUNDAMENTALS_SAMPLE",
        "skill_ids": ["PYTHON_FUNDAMENTALS_SAMPLE"],
        "title": "Python Fundamentals Sample Pack",
        "scope": "Bounded integer arithmetic, list indexing, and slice semantics in Python 3.11.",
        "prerequisites": [],
        "task_families": ["list_indexing", "slice_bounds", "dict_lookup"],
        "languages": ["en", "python"],
        "formats": ["instruction", "chat", "code"],
        "provenance": {
            "license_spdx": "MIT",
            "redistribution_status": "verified_permissive",
            "source_type": "authored_verified_sample",
            "author": "pfolex/verifiable-ai",
        },
        "validator_id": "exact_match_deterministic",
        "build_recipe": "python -c 'from aix_zero.subject_pack import build_python_fundamentals_sample_pack'",
        "limitations": [
            "Small illustrative sample pack only; does not establish broad Python competence.",
            "Contains examples only, not learned adapter or cartridge weights.",
        ],
        "change_history": [{"version": "1.0.0", "date": "2026-11-30", "note": "Initial schema sample"}],
        "source_documents": [
            {
                "doc_id": "doc_py_lists_01",
                "title": "Python List & Slice Semantics",
                "license_spdx": "MIT",
                "text": "Python 0-based indexing uses negative indices from the end; slices [a:b] exclude index b.",
            }
        ],
        "examples": [
            {
                "example_id": "py_idx_01",
                "split": "train",
                "task_family": "list_indexing",
                "prompt": "In Python, what is [10, 20, 30][-1]?",
                "messages": [{"role": "user", "content": "In Python, what is [10, 20, 30][-1]?"}],
                "target": "30",
                "provenance_source": "authored_unit_checked",
            },
            {
                "example_id": "py_slice_01",
                "split": "development",
                "task_family": "slice_bounds",
                "prompt": "In Python, what is len([10, 20, 30, 40][1:3])?",
                "messages": [{"role": "user", "content": "In Python, what is len([10, 20, 30, 40][1:3])?"}],
                "target": "2",
                "provenance_source": "authored_unit_checked",
            },
            {
                "example_id": "py_dict_01",
                "split": "reserved_final",
                "task_family": "dict_lookup",
                "prompt": "In Python, what is {'a': 1}.get('b', 9)?",
                "messages": [{"role": "user", "content": "In Python, what is {'a': 1}.get('b', 9)?"}],
                "target": "9",
                "provenance_source": "authored_unit_checked",
            },
        ],
    }
