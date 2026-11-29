"""Reproducible Open-Model Weakness Investigations & Evidence Register (`#450`).

Tracks verified root-cause classifications (`architecture_tradeoff`, `implementation_defect`,
`training_data_limitation`, `evaluation_artifact`) with minimal reproducers and bounded remedies.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from artifact_io import write_json


def get_weakness_evidence_register() -> List[Dict[str, Any]]:
    """Return the structured, reproducible register of investigated AIX/open-model weaknesses."""
    return [
        {
            "investigation_id": "AIX-ZERO-ROPE-PREFIX-LENGTH-01",
            "model_or_repo": "pfolex/verifiable-ai (AIXZeroModel 817K MoE)",
            "license": "MIT",
            "classification": "architecture_tradeoff",
            "symptom": (
                "A single 49,152-parameter FFN specialist cartridge trained across mixed discovered-subject "
                "prefixes (len(prefix) in 12..41) achieved only 1.34% (2/149) unassisted neural accuracy."
            ),
            "minimal_reproducer": (
                "Compare mixed-length Q:Disc... training vs. exact RoPE prefix-length bucket L=33 "
                "(DISC_NEUROMORPHIC_SPIKING_SYNAPSE, DISC_QUANTUM_TOPOLOGICAL_BRAIDING, DISC_SATELLITE_CONSTELLATION_LINK_BUDGET)."
            ),
            "root_cause": (
                "Rotary Position Embeddings (RoPE) encode sequence index p into Q/K angles. Variable prefix lengths "
                "shift 'num=...;den=...->ratio?' across 22 distinct token offsets, exceeding single-FFN-slot capacity."
            ),
            "bounded_remedy": (
                "Group discovered-subject donor inheritance and training by exact RoPE prefix length len(prefix) "
                "in aix_zero/routed_specialist_training.py and aix_zero/meta_ai_autopilot.py."
            ),
            "measured_outcome": {
                "baseline_mixed_prefix_accuracy": 0.0134,
                "remedy_bucket_l33_unseen_accuracy": 1.0,
                "overall_discovered_sme_accuracy_cycle_273": 0.247,
                "scope_limit": "Applies to fixed-template ratio domains with matching prefix lengths; does not solve arbitrary open-ended prompt lengths.",
            },
        },
        {
            "investigation_id": "AIX-ZERO-SHA256-DTYPE-MISMATCH-02",
            "model_or_repo": "pfolex/verifiable-ai (SparseExpertCartridgeBank)",
            "license": "MIT",
            "classification": "implementation_defect",
            "symptom": (
                "Routed arena evaluation silently fell back to the unrouted base model (4.39% neural-only), "
                "even after specialist cartridges passed validation."
            ),
            "minimal_reproducer": (
                "Compare compute_model_state_sha256(model) hashing str((shape, str(dtype))) vs "
                "run_frontier_arena_evaluation hashing str((shape, dtype))."
            ),
            "root_cause": (
                "String formatting mismatch ('torch.float32' vs torch.float32) caused base_checkpoint_sha256 "
                "verification in install_cartridge to fail closed."
            ),
            "bounded_remedy": "Aligned compute_model_state_sha256 in aix_zero/routed_specialist_training.py to hash val.dtype.",
            "measured_outcome": {
                "before_fix_raw_neural_arena": 0.0439,
                "after_fix_raw_neural_arena_cycle_243": 0.4474,
                "scope_limit": "Fixes base-checkpoint identity check only; individual domain accuracy still depends on specialist loss < 0.08.",
            },
        },
    ]


def export_weakness_register(output_path: Path) -> Dict[str, Any]:
    """Write the verified weakness investigation register JSON artifact."""
    entries = get_weakness_evidence_register()
    payload = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "investigation_count": len(entries),
        "investigations": entries,
    }
    write_json(payload, Path(output_path))
    return payload
