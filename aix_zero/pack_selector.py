"""Select verified subject packs for source-grounded retrieval or isolated model adaptation (#460)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from aix_zero.skill_registry import CanonicalSkillRegistry, normalize_skill_id_and_alias
from aix_zero.subject_pack import ALLOWED_PACK_LICENSES, SUBJECT_PACK_SCHEMA_VERSION


def verify_pack_directory(pack_dir: Path) -> Dict[str, Any]:
    """Verify pack manifest schema, permissive license, and split SHA-256 digests."""
    pdir = Path(pack_dir)
    m_path = pdir / "manifest.json"
    if not m_path.is_file():
        raise FileNotFoundError(f"Pack manifest not found: {m_path}")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    if str(manifest.get("schema_version")) != SUBJECT_PACK_SCHEMA_VERSION:
        raise ValueError(f"Unsupported pack schema_version: {manifest.get('schema_version')!r}")

    prov = manifest.get("provenance", {})
    lic = str(prov.get("license_spdx", ""))
    if lic not in ALLOWED_PACK_LICENSES or prov.get("redistribution_status") != "verified_permissive":
        raise ValueError(f"Pack provenance/license not eligible: {prov}")

    for sp, expected_sha in manifest.get("split_sha256", {}).items():
        sp_file = pdir / manifest["split_files"][sp]
        if not sp_file.is_file():
            raise FileNotFoundError(f"Missing pack split file: {sp_file}")
        actual_sha = hashlib.sha256(sp_file.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"Corrupt pack file {sp_file.name}: SHA-256 mismatch")

    return manifest


def select_and_execute_with_pack(
    *,
    task_query: str,
    target_skill_id: str,
    pack_dir: Path,
    mode: str,
    registry: CanonicalSkillRegistry,
) -> Dict[str, Any]:
    """Resolve task to canonical skill, verify pack integrity, and execute retrieval or report adaptation eligibility.

    Downloading/selecting a pack never confers expertise.
    """
    if mode not in ("retrieval", "adaptation"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'retrieval' or 'adaptation'")

    canon_skill, _ = normalize_skill_id_and_alias(target_skill_id)
    if canon_skill not in registry.skills:
        return {
            "status": "REJECTED_UNKNOWN_SKILL",
            "target_skill_id": canon_skill,
            "assistance_mode": "none",
            "grants_expertise": False,
        }

    manifest = verify_pack_directory(pack_dir)
    if manifest["subject_id"] != canon_skill and canon_skill not in manifest.get("skill_ids", []):
        return {
            "status": "REJECTED_WRONG_SUBJECT_PACK",
            "expected_skill": canon_skill,
            "pack_subject_id": manifest["subject_id"],
            "grants_expertise": False,
        }

    if mode == "retrieval":
        docs_path = Path(pack_dir) / "source_documents.jsonl"
        docs = [json.loads(line) for line in docs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        query_terms = {w.lower() for w in task_query.split() if len(w) >= 3}
        citations = []
        for d in docs:
            text_l = (d.get("title", "") + " " + d.get("text", "")).lower()
            overlap = sum(1 for t in query_terms if t in text_l)
            if overlap > 0 or not query_terms:
                citations.append({"doc_id": d["doc_id"], "title": d["title"], "passage": d["text"]})
        if not citations:
            return {
                "status": "ABSTAIN_MISSING_SUPPORT",
                "target_skill_id": canon_skill,
                "assistance_mode": "retrieval_only",
                "citations": [],
                "grants_expertise": False,
            }
        return {
            "status": "RETRIEVAL_CITED",
            "target_skill_id": canon_skill,
            "assistance_mode": "retrieval_only",
            "citations": citations,
            "pack_subject_id": manifest["subject_id"],
            "grants_expertise": False,
        }

    # Adaptation mode: only train.jsonl is eligible (never reserved_final.jsonl)
    train_path = Path(pack_dir) / manifest["split_files"]["train"]
    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {
        "status": "ELIGIBLE_FOR_ISOLATED_ADAPTATION",
        "target_skill_id": canon_skill,
        "assistance_mode": "isolated_adaptation_plan",
        "eligible_train_count": len(train_rows),
        "reserved_final_excluded": True,
        "proficiency_qualified": registry.is_proficiency_qualified(canon_skill),
        "grants_expertise": False,
    }
