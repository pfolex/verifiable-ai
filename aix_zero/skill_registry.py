"""Canonical Capability Registry & Evidence-Bound Proficiency (`#452`, `#453`).

Provides:
1. `CanonicalSkillRegistry`: Versioned registry with stable skill IDs, prerequisites
   (acyclic-validated), explicit `_Vn` alias normalization (preventing versioned labels or
   copied weights from inflating distinct skill counts), validator contracts, and limitations.
2. Evidence-bound proficiency tracking: strictly separates `registered`, `trained`, `evaluated`,
   and `proficiency_qualified` counts, binding every evidence record to model/tokenizer/cartridge
   SHA-256, execution mode, dataset revision, sample counts, and Wilson 95% CI.
3. `migrate_discovered_registry_to_canonical`: Non-destructive migration/audit of legacy
   `discovered_subjects_registry.json` without modifying model weights or retroactively certifying.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set

from artifact_io import write_json
from aix_zero.routed_specialist_training import wilson_score_interval


REGISTRY_SCHEMA_VERSION = "1.0.0"
_VN_SUFFIX_RE = re.compile(r"_V\d+$")


def normalize_skill_id_and_alias(raw_id: str) -> tuple[str, Optional[str]]:
    """Normalize repeated `_V2`, `_V3`, ... versioned subject suffixes to a canonical skill ID."""
    s = str(raw_id).strip()
    if _VN_SUFFIX_RE.search(s):
        canonical = _VN_SUFFIX_RE.sub("", s)
        return canonical, s
    return s, None


class CanonicalSkillRegistry:
    """Versioned canonical capability registry with prerequisite DAG & evidence-bound proficiency."""

    def __init__(self, *, min_proficiency_samples: int = 8, min_proficiency_accuracy: float = 0.75) -> None:
        self.min_proficiency_samples = int(min_proficiency_samples)
        self.min_proficiency_accuracy = float(min_proficiency_accuracy)
        self.skills: Dict[str, Dict[str, Any]] = {}
        self.alias_to_canonical: Dict[str, str] = {}
        self.evidence: Dict[str, List[Dict[str, Any]]] = {}
        self.trained_skills: Set[str] = set()

    def register_skill(
        self,
        *,
        skill_id: str,
        title: str,
        domain: str,
        definition: str,
        task_family: str,
        validator_id: str,
        evaluation_protocol: str,
        prerequisites: Sequence[str] = (),
        aliases: Sequence[str] = (),
        known_limitations: str = "Scoped diagnostic verification only; not broad general expertise.",
    ) -> None:
        sid = str(skill_id).strip()
        if not sid:
            raise ValueError("skill_id must be non-empty")
        if sid in self.skills:
            raise ValueError(f"Duplicate skill_id rejected: {sid!r}")
        if sid in self.alias_to_canonical:
            raise ValueError(f"skill_id {sid!r} conflicts with an existing alias")

        clean_aliases: List[str] = []
        for al in aliases:
            al_s = str(al).strip()
            if not al_s or al_s == sid:
                continue
            if al_s in self.skills or (al_s in self.alias_to_canonical and self.alias_to_canonical[al_s] != sid):
                raise ValueError(f"Alias {al_s!r} conflicts with existing skill or alias")
            self.alias_to_canonical[al_s] = sid
            clean_aliases.append(al_s)

        self.skills[sid] = {
            "skill_id": sid,
            "title": str(title),
            "domain": str(domain),
            "definition": str(definition),
            "task_family": str(task_family),
            "validator_id": str(validator_id),
            "evaluation_protocol": str(evaluation_protocol),
            "prerequisites": [str(p) for p in prerequisites],
            "aliases": sorted(set(clean_aliases)),
            "known_limitations": str(known_limitations),
        }
        self._validate_prerequisite_dag()

    def register_alias(self, alias_id: str, canonical_skill_id: str) -> None:
        al_s = str(alias_id).strip()
        can_s = str(canonical_skill_id).strip()
        if can_s not in self.skills:
            raise KeyError(f"Cannot alias {al_s!r} to unknown canonical skill {can_s!r}")
        if al_s in self.skills:
            raise ValueError(f"Alias {al_s!r} collides with canonical skill ID")
        self.alias_to_canonical[al_s] = can_s
        if al_s not in self.skills[can_s]["aliases"]:
            self.skills[can_s]["aliases"].append(al_s)
            self.skills[can_s]["aliases"].sort()

    def resolve_skill_id(self, skill_or_alias: str) -> str:
        s = str(skill_or_alias).strip()
        if s in self.skills:
            return s
        if s in self.alias_to_canonical:
            return self.alias_to_canonical[s]
        raise KeyError(f"Unknown skill or alias: {s!r}")

    def _validate_prerequisite_dag(self) -> None:
        visiting: Set[str] = set()
        visited: Set[str] = set()

        def _dfs(node: str) -> None:
            if node in visiting:
                raise ValueError(f"Prerequisite cycle detected involving skill {node!r}")
            if node in visited or node not in self.skills:
                return
            visiting.add(node)
            for pre in self.skills[node]["prerequisites"]:
                _dfs(pre)
            visiting.remove(node)
            visited.add(node)

        for sid in self.skills:
            _dfs(sid)

    def mark_trained(self, skill_or_alias: str) -> None:
        self.trained_skills.add(self.resolve_skill_id(skill_or_alias))

    def record_evidence(
        self,
        *,
        skill_or_alias: str,
        model_sha256: str,
        tokenizer_sha256: str,
        cartridge_sha256: Optional[str],
        execution_mode: str,
        dataset_revision: str,
        sample_count: int,
        correct_count: int,
        trace_verified_count: Optional[int] = None,
        is_synthetic_fixture: bool = False,
        stale: bool = False,
    ) -> Dict[str, Any]:
        sid = self.resolve_skill_id(skill_or_alias)
        if sample_count < 0 or correct_count < 0 or correct_count > sample_count:
            raise ValueError("Invalid sample_count / correct_count")
        acc = round(correct_count / max(1, sample_count), 4) if sample_count > 0 else 0.0
        ci_lo, ci_hi = wilson_score_interval(correct_count, sample_count)
        rec = {
            "skill_id": sid,
            "model_sha256": str(model_sha256),
            "tokenizer_sha256": str(tokenizer_sha256),
            "cartridge_sha256": cartridge_sha256,
            "execution_mode": str(execution_mode),
            "dataset_revision": str(dataset_revision),
            "sample_count": int(sample_count),
            "correct_count": int(correct_count),
            "accuracy": acc,
            "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "trace_verified_count": trace_verified_count,
            "is_synthetic_fixture": bool(is_synthetic_fixture),
            "stale": bool(stale),
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.evidence.setdefault(sid, []).append(rec)
        return rec

    def is_proficiency_qualified(self, skill_id: str) -> bool:
        recs = self.evidence.get(skill_id, [])
        for rec in recs:
            if (
                not rec["stale"]
                and not rec["is_synthetic_fixture"]
                and rec["execution_mode"] == "neural_only"
                and rec["sample_count"] >= self.min_proficiency_samples
                and rec["accuracy"] >= self.min_proficiency_accuracy
            ):
                return True
        return False

    def summary(self) -> Dict[str, Any]:
        qualified = [sid for sid in self.skills if self.is_proficiency_qualified(sid)]
        return {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "registered_canonical_skill_count": len(self.skills),
            "normalized_alias_count": len(self.alias_to_canonical),
            "trained_skill_count": len(self.trained_skills),
            "evaluated_skill_count": len(self.evidence),
            "proficiency_qualified_count": len(qualified),
            "qualified_skills": sorted(qualified),
        }

    def export_json(self, output_path: Path) -> Dict[str, Any]:
        payload = {
            **self.summary(),
            "skills": self.skills,
            "alias_to_canonical": self.alias_to_canonical,
            "evidence": self.evidence,
        }
        write_json(payload, Path(output_path))
        return payload


def migrate_discovered_registry_to_canonical(discovered_registry_path: Path) -> Dict[str, Any]:
    """Non-destructively normalize `_Vn` aliases in `discovered_subjects_registry.json` without
    altering model weights or retroactively certifying skills.
    """
    raw = json.loads(Path(discovered_registry_path).read_text(encoding="utf-8"))
    subjects = raw.get("subjects", {})
    reg = CanonicalSkillRegistry()

    # Pass 1: register canonical IDs first
    deferred_aliases: List[tuple[str, str]] = []
    for subj_id, meta in sorted(subjects.items()):
        canon, alias = normalize_skill_id_and_alias(subj_id)
        if alias is None:
            reg.register_skill(
                skill_id=canon,
                title=meta.get("title", canon),
                domain=meta.get("category", "discovered_subject"),
                definition=meta.get("formula", "ratio = num / den"),
                task_family="discovered_ratio_template",
                validator_id="verify_r1_reasoning_trace",
                evaluation_protocol="heldout_neural_only_exact_match",
            )
        else:
            deferred_aliases.append((alias, canon))

    # Pass 2: attach `_Vn` aliases (or register base if base wasn't present)
    for alias, canon in deferred_aliases:
        if canon not in reg.skills:
            meta = subjects[alias]
            reg.register_skill(
                skill_id=canon,
                title=meta.get("title", canon),
                domain=meta.get("category", "discovered_subject"),
                definition=meta.get("formula", "ratio = num / den"),
                task_family="discovered_ratio_template",
                validator_id="verify_r1_reasoning_trace",
                evaluation_protocol="heldout_neural_only_exact_match",
            )
        reg.register_alias(alias, canon)

    return reg.summary()
