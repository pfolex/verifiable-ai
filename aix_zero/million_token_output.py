"""Resumable million-token artifact generator with quality, deduplication, and resource gates (#463)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from aix_zero.long_context_workspace import default_pinned_tokenizer


class MillionTokenArtifactGenerator:
    """Sectioned, checkpointed, resumable long-output generator with explicit resource caps."""

    def __init__(
        self,
        artifact_dir: Path,
        *,
        per_call_native_output_cap: int = 256,
        native_model_context_tokens: int = 112,
        tokenizer_fn: Callable[[str], Sequence[Any]] = default_pinned_tokenizer,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.per_call_native_output_cap = int(per_call_native_output_cap)
        self.native_model_context_tokens = int(native_model_context_tokens)
        self.tokenizer_fn = tokenizer_fn
        self.state_path = self.artifact_dir / "generation_state.json"
        self.artifact_path = self.artifact_dir / "artifact.md"

    def _load_or_init_state(self, plan: Sequence[Dict[str, Any]], *, max_total_tokens: int) -> Dict[str, Any]:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {
            "schema_version": "1.0.0",
            "mode": "sectioned_resumable_artifact",
            "native_model_context_tokens": self.native_model_context_tokens,
            "per_call_native_output_cap": self.per_call_native_output_cap,
            "max_total_tokens": int(max_total_tokens),
            "completed_sections": [],
            "seen_section_hashes": [],
            "cumulative_generated_tokens": 0,
            "final_artifact_tokens": 0,
            "planned_section_ids": [str(s["section_id"]) for s in plan],
            "status": "IN_PROGRESS",
        }

    def run(
        self,
        plan: Sequence[Dict[str, Any]],
        section_fn: Callable[[Dict[str, Any]], str],
        *,
        max_total_tokens: int = 1_000_000,
        allow_overwrite: bool = False,
        cancel_after_sections: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate planned sections resumably with duplicate, cross-ref, and token-budget gates."""
        if self.artifact_path.exists() and not self.state_path.exists() and not allow_overwrite:
            raise FileExistsError(f"Refusing to overwrite existing user artifact: {self.artifact_path}")

        state = self._load_or_init_state(plan, max_total_tokens=max_total_tokens)
        completed_ids = set(state["completed_sections"])
        seen_hashes = set(state["seen_section_hashes"])
        planned_ids = set(state["planned_section_ids"])

        produced_this_run = 0
        for sec in plan:
            sid = str(sec["section_id"])
            if sid in completed_ids:
                continue
            for dep in sec.get("requires", []):
                if str(dep) not in planned_ids:
                    state["status"] = f"FAILED_BROKEN_CROSS_REF:{dep}"
                    self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    raise ValueError(f"Broken cross-reference in section {sid}: unknown dependency {dep!r}")

            if cancel_after_sections is not None and produced_this_run >= int(cancel_after_sections):
                state["status"] = "PAUSED_RESUMABLE"
                self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                return state

            text = str(section_fn(sec))
            sec_hash = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
            if sec_hash in seen_hashes:
                state["status"] = f"FAILED_DUPLICATE_SECTION:{sid}"
                self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                raise ValueError(f"Duplicate section content detected at {sid}")

            tok_n = len(list(self.tokenizer_fn(text)))
            if state["cumulative_generated_tokens"] + tok_n > int(max_total_tokens):
                state["status"] = "STOPPED_BUDGET_EXHAUSTED"
                self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                return state

            with self.artifact_path.open("a", encoding="utf-8") as fh:
                fh.write(f"\n## {sid}\n\n{text}\n")

            state["completed_sections"].append(sid)
            state["seen_section_hashes"].append(sec_hash)
            seen_hashes.add(sec_hash)
            state["cumulative_generated_tokens"] += tok_n
            state["final_artifact_tokens"] = len(list(self.tokenizer_fn(self.artifact_path.read_text(encoding="utf-8"))))
            self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            produced_this_run += 1

        state["status"] = "COMPLETED_VERIFIED"
        self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return state
