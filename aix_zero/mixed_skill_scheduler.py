"""Bounded Mixed-Skill Curriculum Scheduler (`#454`).

Interleaves training examples across canonical skills from `CanonicalSkillRegistry`:
- Deduplicates shared prompts and normalizes `_Vn` aliases so repeated subject names cannot dominate.
- Respects prerequisite availability, development-failure weighting, and training-only retention replay.
- Enforces strict `max_examples` and `max_tokens` budgets and tracks coverage & starvation.
"""
from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Optional, Sequence, Set

from aix_zero.skill_registry import CanonicalSkillRegistry


class MixedSkillCurriculumScheduler:
    """Deterministic, budget-bounded scheduler over arbitrarily large canonical skill registries."""

    def __init__(self, registry: CanonicalSkillRegistry, *, seed: int = 42) -> None:
        self.registry = registry
        self.seed = int(seed)
        self.visit_counts: Dict[str, int] = {sid: 0 for sid in registry.skills}

    def schedule_batch(
        self,
        examples_by_skill: Dict[str, List[Dict[str, Any]]],
        *,
        failure_rates: Optional[Dict[str, float]] = None,
        max_examples: int = 32,
        max_tokens: int = 4096,
        retention_replay_fraction: float = 0.2,
        completed_skills: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """Select a bounded, prerequisite-respecting, deduplicated mixed-skill batch."""
        rng = random.Random(self.seed)
        done_set = set(completed_skills) if completed_skills is not None else set(self.registry.trained_skills)
        f_rates = failure_rates or {}

        # Normalize aliases into canonical skill buckets and deduplicate prompts
        canonical_pool: Dict[str, List[Dict[str, Any]]] = {}
        seen_prompts: Set[str] = set()
        eligible_examples = 0
        for raw_skill, rows in examples_by_skill.items():
            canon_sid = self.registry.resolve_skill_id(raw_skill)
            skill_meta = self.registry.skills[canon_sid]
            prereqs = set(skill_meta.get("prerequisites", []))
            if not prereqs.issubset(done_set):
                continue
            for r in rows:
                p_text = str(r.get("prompt", "")).strip()
                p_hash = hashlib.sha256(p_text.encode("utf-8")).hexdigest()
                if not p_text or p_hash in seen_prompts:
                    continue
                seen_prompts.add(p_hash)
                eligible_examples += 1
                canonical_pool.setdefault(canon_sid, []).append({**r, "canonical_skill_id": canon_sid})

        # Rank skills by failure weight + inverse visit count (anti-starvation)
        def _priority(sid: str) -> tuple[float, float]:
            fail_w = float(f_rates.get(sid, 0.5))
            visits = self.visit_counts.get(sid, 0)
            return (fail_w - 0.1 * visits, rng.random())

        ordered_skills = sorted(canonical_pool.keys(), key=_priority, reverse=True)
        retention_skills = [sid for sid in ordered_skills if sid in self.registry.trained_skills]
        new_skills = [sid for sid in ordered_skills if sid not in self.registry.trained_skills]

        target_ret = min(len(retention_skills), int(round(max_examples * retention_replay_fraction)))
        selected: List[Dict[str, Any]] = []
        used_tokens = 0
        visited_skills: Set[str] = set()

        def _try_add(sid: str) -> bool:
            nonlocal used_tokens
            bucket = canonical_pool.get(sid, [])
            if not bucket:
                return False
            ex = bucket.pop(0)
            toks = int(ex.get("token_count") or (len(ex["prompt"]) + len(str(ex.get("completion", ""))) + 2))
            if used_tokens + toks > int(max_tokens):
                return False
            selected.append(ex)
            used_tokens += toks
            visited_skills.add(sid)
            self.visit_counts[sid] = self.visit_counts.get(sid, 0) + 1
            return True

        # 1. Retention replay slice
        for sid in retention_skills[:target_ret]:
            if len(selected) >= int(max_examples):
                break
            _try_add(sid)

        # 2. Round-robin interleave across remaining skills up to exact budgets
        round_list = new_skills + retention_skills
        progressed = True
        while len(selected) < int(max_examples) and progressed:
            progressed = False
            for sid in round_list:
                if len(selected) >= int(max_examples):
                    break
                if _try_add(sid):
                    progressed = True

        starved = [sid for sid in canonical_pool if sid not in visited_skills]
        return {
            "seed": self.seed,
            "eligible_examples": eligible_examples,
            "selected_examples_count": len(selected),
            "used_tokens": used_tokens,
            "max_examples": int(max_examples),
            "max_tokens": int(max_tokens),
            "covered_skill_count": len(visited_skills),
            "starved_eligible_skill_count": len(starved),
            "batch": selected,
        }
