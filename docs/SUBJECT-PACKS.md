# AIX Subject Packs (`#458`)

Subject packs are versioned, permissively licensed datasets of verified examples and source documents stored under `subject_packs/<subject_id>/`. A valid pack **never** includes learned weights or grants automatic SME certification.

## Schema & Rules (`aix_zero/subject_pack.py`)
- **Canonical IDs:** `subject_id` and `skill_ids` must be canonical (no `_Vn` aliases).
- **Split Separation:** `source_documents.jsonl`, `train.jsonl`, `development.jsonl`, and `reserved_final.jsonl` are exported separately with zero prompt or `task_family` overlap into `reserved_final`.
- **Quarantine:** Unknown provenance, disallowed licenses, duplicate IDs, and conflicting answers for identical prompts are rejected before export.
- **Sample Pack:** `subject_packs/python_fundamentals_sample/` (`PYTHON_FUNDAMENTALS_SAMPLE`).
