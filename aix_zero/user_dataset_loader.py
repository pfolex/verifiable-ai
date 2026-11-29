"""User Dataset Ingestion, Native Chat Rendering & Split Isolation (`#440`, `#447`).

Supports versioned JSONL schemas for:
- `instruction_chat`: `{"task_id", "messages": [{"role", "content"}], "target", "source", "license", "task_family", "split"}`
- `code_task`: `{"task_id", "prompt", "target", "test_code", "source", "license", "task_family", "split"}`

Enforces:
1. Strict typed string fields (no null/coerced non-text values) and globally unique `task_id`.
2. Backend-owned `render_messages` & `count_example_tokens` (native HF chat templates or AIX-Zero).
3. Complete-target context fit check (never silently truncating target completions).
4. Frozen split manifests (`train`, `development`, `retention`, `reserved_final`) with enforced
   disjoint `task_family` across train/eval splits and zero cross-split prompt overlap.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from artifact_io import write_json


DATASET_SCHEMA_VERSION = "1.1.0"
VALID_SPLITS: Set[str] = {"train", "development", "retention", "reserved_final"}
VALID_CHAT_ROLES: Set[str] = {"system", "user", "assistant"}
VALID_TASK_FORMATS: Set[str] = {"instruction_chat", "code_task"}


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _strict_nonempty_str(row: Dict[str, Any], key: str) -> Optional[str]:
    val = row.get(key)
    if not isinstance(val, str):
        return None
    s = val.strip()
    return s if s else None


def load_and_validate_user_jsonl_dataset(
    jsonl_path: Path,
    *,
    task_format: str = "instruction_chat",
    backend: Any = None,
    tokenizer: Any = None,
    max_seq_len: int = 512,
    enforce_disjoint_families: bool = True,
    manifest_output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load, validate, deduplicate, and freeze split manifests for a user-supplied JSONL dataset."""
    if task_format not in VALID_TASK_FORMATS:
        raise ValueError(f"Unsupported task_format {task_format!r}; expected one of {sorted(VALID_TASK_FORMATS)}")
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Dataset JSONL not found: {p}")

    exclusions: Dict[str, List[Dict[str, Any]]] = {
        "malformed_row": [],
        "missing_provenance": [],
        "unsupported_role": [],
        "invalid_split": [],
        "duplicate_task_id": [],
        "overlength_target": [],
        "intra_split_duplicate": [],
    }
    accepted_by_split: Dict[str, List[Dict[str, Any]]] = {sp: [] for sp in VALID_SPLITS}
    seen_prompt_hashes_by_split: Dict[str, Set[str]] = {sp: set() for sp in VALID_SPLITS}
    seen_task_ids: Set[str] = set()
    eligible_tokens = 0
    total_rows = 0

    for lineno, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        total_rows += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            exclusions["malformed_row"].append({"line": lineno, "reason": f"json_error:{exc}"})
            continue
        if not isinstance(row, dict):
            exclusions["malformed_row"].append({"line": lineno, "reason": "row_not_object"})
            continue

        task_id = _strict_nonempty_str(row, "task_id")
        target = _strict_nonempty_str(row, "target")
        source = _strict_nonempty_str(row, "source")
        license_id = _strict_nonempty_str(row, "license")
        task_family = _strict_nonempty_str(row, "task_family")
        split = _strict_nonempty_str(row, "split")

        if task_id is None or target is None:
            exclusions["malformed_row"].append({"line": lineno, "task_id": row.get("task_id"), "reason": "invalid_or_null_task_id_or_target"})
            continue
        if task_id in seen_task_ids:
            exclusions["duplicate_task_id"].append({"line": lineno, "task_id": task_id})
            continue
        if source is None or license_id is None or task_family is None:
            exclusions["missing_provenance"].append({"line": lineno, "task_id": task_id, "reason": "source_license_and_task_family_must_be_nonempty_strings"})
            continue
        if split not in VALID_SPLITS:
            exclusions["invalid_split"].append({"line": lineno, "task_id": task_id, "split": row.get("split")})
            continue

        prompt_text = ""
        if task_format == "instruction_chat":
            msgs = row.get("messages")
            if not isinstance(msgs, list) or not msgs:
                exclusions["malformed_row"].append({"line": lineno, "task_id": task_id, "reason": "missing_messages"})
                continue
            bad_role = False
            clean_msgs: List[Dict[str, str]] = []
            for m in msgs:
                if (
                    not isinstance(m, dict)
                    or m.get("role") not in VALID_CHAT_ROLES
                    or not isinstance(m.get("content"), str)
                    or not m.get("content", "").strip()
                ):
                    bad_role = True
                    break
                clean_msgs.append({"role": m["role"], "content": m["content"]})
            if bad_role:
                exclusions["unsupported_role"].append({"line": lineno, "task_id": task_id})
                continue
            if backend is not None and hasattr(backend, "render_messages"):
                prompt_text = backend.render_messages(clean_msgs)
            else:
                prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in clean_msgs)
        else:
            p_raw = _strict_nonempty_str(row, "prompt")
            t_raw = _strict_nonempty_str(row, "test_code")
            if p_raw is None or t_raw is None:
                exclusions["malformed_row"].append({"line": lineno, "task_id": task_id, "reason": "code_task_requires_nonempty_prompt_and_test_code"})
                continue
            prompt_text = p_raw

        # Backend-owned token counting (supports both HF PreTrainedTokenizer and custom AIX tokenizer)
        if backend is not None and hasattr(backend, "count_example_tokens"):
            total_len = int(backend.count_example_tokens(prompt_text, target))
        elif tokenizer is not None:
            if hasattr(tokenizer, "apply_chat_template") and hasattr(tokenizer, "eos_token_id"):
                p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                c_ids = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
            else:
                p_ids = tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
                c_ids = tokenizer.encode(target, add_bos=False, add_eos=True)
            total_len = len(p_ids) + len(c_ids)
        else:
            total_len = len(prompt_text) + len(target) + 2

        if total_len > int(max_seq_len):
            exclusions["overlength_target"].append({"line": lineno, "task_id": task_id, "tokens": total_len, "max_seq_len": int(max_seq_len)})
            continue

        p_hash = _content_hash(prompt_text)
        if p_hash in seen_prompt_hashes_by_split[split]:
            exclusions["intra_split_duplicate"].append({"line": lineno, "task_id": task_id, "split": split})
            continue
        seen_task_ids.add(task_id)
        seen_prompt_hashes_by_split[split].add(p_hash)
        eligible_tokens += total_len

        accepted_by_split[split].append(
            {
                "task_id": task_id,
                "prompt_text": prompt_text,
                "prompt_sha256": p_hash,
                "target": target,
                "target_sha256": _content_hash(target),
                "source": source,
                "license": license_id,
                "task_family": task_family,
                "split": split,
                "token_count": total_len,
                "raw": row,
            }
        )

    # Audit cross-split prompt overlap across ALL splits (train vs eval AND eval vs eval)
    split_names = sorted(VALID_SPLITS)
    for i, sp_a in enumerate(split_names):
        for sp_b in split_names[i + 1 :]:
            overlap = seen_prompt_hashes_by_split[sp_a] & seen_prompt_hashes_by_split[sp_b]
            if overlap:
                raise ValueError(f"Cross-split prompt leakage detected between {sp_a!r} and {sp_b!r}")

    # Enforce disjoint task_family across train vs evaluation splits when requested
    if enforce_disjoint_families:
        train_families = {r["task_family"] for r in accepted_by_split["train"]}
        for eval_sp in ("development", "retention", "reserved_final"):
            eval_families = {r["task_family"] for r in accepted_by_split[eval_sp]}
            shared_fams = sorted(train_families & eval_families)
            if shared_fams:
                raise ValueError(
                    f"Task-family leakage between 'train' and {eval_sp!r}: {shared_fams}"
                )

    manifest = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "dataset_path": str(p.resolve()),
        "dataset_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "task_format": task_format,
        "max_seq_len": int(max_seq_len),
        "enforce_disjoint_families": bool(enforce_disjoint_families),
        "total_rows_offered": total_rows,
        "eligible_sample_count": sum(len(v) for v in accepted_by_split.values()),
        "eligible_token_count": eligible_tokens,
        "split_counts": {sp: len(rows) for sp, rows in accepted_by_split.items()},
        "exclusion_counts": {k: len(v) for k, v in exclusions.items()},
        "exclusions": exclusions,
        "cross_split_prompt_leakage_count": 0,
        "splits": {
            sp: [
                {
                    "task_id": r["task_id"],
                    "prompt_sha256": r["prompt_sha256"],
                    "target_sha256": r["target_sha256"],
                    "source": r["source"],
                    "license": r["license"],
                    "task_family": r["task_family"],
                    "token_count": r["token_count"],
                }
                for r in rows
            ]
            for sp, rows in accepted_by_split.items()
        },
    }
    if manifest_output_path is not None:
        write_json(manifest, Path(manifest_output_path))
    return {"manifest": manifest, "accepted_by_split": accepted_by_split}
