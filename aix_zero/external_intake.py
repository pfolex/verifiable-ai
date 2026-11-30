"""External open-source dataset/code/model intake gating & isolated reproduction (#465)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from aix_zero.backend_interface import AIXZeroBackendAdapter


ALLOWED_INTAKE_KINDS = frozenset({"dataset", "code_dependency", "architecture_idea", "weight_update"})
ALLOWED_INTAKE_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "CC-BY-4.0"})


def validate_external_intake_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate provenance, license, pinned revision, and sanitize untrusted README text."""
    kind = str(record.get("kind", "")).strip()
    if kind not in ALLOWED_INTAKE_KINDS:
        raise ValueError(f"Unsupported intake kind {kind!r}; expected {sorted(ALLOWED_INTAKE_KINDS)}")
    lic = str(record.get("license_spdx", "")).strip()
    if lic not in ALLOWED_INTAKE_LICENSES:
        raise ValueError(f"Disallowed license {lic!r} for external intake {record.get('source_id')}")
    rev = str(record.get("upstream_revision", "")).strip()
    url = str(record.get("source_url", "")).strip()
    if not rev or not url:
        raise ValueError("External intake must pin upstream_revision and source_url")

    raw_readme = str(record.get("untrusted_readme_excerpt", ""))
    return {
        "source_id": str(record["source_id"]),
        "kind": kind,
        "license_spdx": lic,
        "upstream_revision": rev,
        "source_url": url,
        "auto_execute_readme": False,
        "untrusted_readme_sha256": hashlib.sha256(raw_readme.encode("utf-8")).hexdigest(),
        "approved_for_isolated_experiment": True,
    }


def run_bounded_intake_experiment(
    *,
    intake_record: Dict[str, Any],
    checkpoint_path: Path,
    train_examples: Sequence[Dict[str, str]],
    heldout_examples: Sequence[Dict[str, str]],
    retention_examples: Sequence[Dict[str, str]],
    output_dir: Path,
    steps: int = 3,
    lr: float = 1e-3,
) -> Dict[str, Any]:
    """Run an isolated candidate intake experiment with explicit RETAIN/REJECT decision."""
    validated = validate_external_intake_record(intake_record)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base = AIXZeroBackendAdapter(checkpoint_path)
    base_held = sum(1 for ex in heldout_examples if ex["gold"] in base.generate(ex["prompt"], max_new_tokens=16)["completion"])
    base_ret = sum(1 for ex in retention_examples if ex["gold"] in base.generate(ex["prompt"], max_new_tokens=16)["completion"])

    cand = AIXZeroBackendAdapter(checkpoint_path)
    tr = cand.train_step(list(train_examples), lr=lr, steps=steps)
    cand_held = sum(1 for ex in heldout_examples if ex["gold"] in cand.generate(ex["prompt"], max_new_tokens=16)["completion"])
    cand_ret = sum(1 for ex in retention_examples if ex["gold"] in cand.generate(ex["prompt"], max_new_tokens=16)["completion"])

    decision = "RETAIN" if (cand_held > base_held and cand_ret >= base_ret) else "REJECT_NO_HELDOUT_GAIN_OR_REGRESSION"
    report = {
        "schema_version": "1.0.0",
        "intake": validated,
        "baseline": {"heldout_hits": base_held, "retention_hits": base_ret},
        "candidate": {
            "heldout_hits": cand_held,
            "retention_hits": cand_ret,
            "pre_loss": tr["pre_loss"],
            "post_loss": tr["post_loss"],
        },
        "decision": decision,
        "auto_merged_to_live": False,
    }
    (out / "intake_experiment_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
