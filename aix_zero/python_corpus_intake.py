"""Permissive-license, AST-verified Python & worktree-patch replay loader (#504, #505).

Strictly excludes held-out `test`/`validation` splits and verifies every Python snippet
via `ast.parse` before returning training pairs.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_permissive_python_train_rows(
    repo_root: Path,
    *,
    mbpp_limit: int = 60,
    workspace_limit: int = 40,
) -> List[Dict[str, str]]:
    """Load `train`-split MBPP functions + AST-verified local Python functions."""
    rows: List[Dict[str, str]] = []
    if int(mbpp_limit) > 0:
        try:
            from datasets import load_dataset
            ds = load_dataset("google-research-datasets/mbpp", "full", split=f"train[:{int(mbpp_limit)}]")
            for ex in ds:
                text = str(ex.get("text", "")).strip()
                code = str(ex.get("code", "")).strip()
                if not text or not code:
                    continue
                try:
                    ast.parse(code)
                except SyntaxError:
                    continue
                rows.append({
                    "prompt": f"Q:PyTrain:{text}\n```python\n",
                    "completion": f"{code}\n```",
                    "source": "mbpp_train_apache2",
                })
        except Exception:
            pass

    if int(workspace_limit) > 0:
        root = Path(repo_root)
        scan_dirs = [root / "external_workspace", root / "aix_zero"]
        for base in scan_dirs:
            if not base.is_dir():
                continue
            for py_file in sorted(base.rglob("*.py")):
                if len(rows) >= int(mbpp_limit) + int(workspace_limit):
                    break
                if ".venv" in py_file.parts or "__pycache__" in py_file.parts:
                    continue
                try:
                    src = py_file.read_text(encoding="utf-8")
                    tree = ast.parse(src)
                except Exception:
                    continue
                lines = src.splitlines()
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef):
                        doc = ast.get_docstring(node)
                        end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                        span = end_ln - node.lineno + 1
                        if doc and 4 <= span <= 28:
                            fn_src = "\n".join(lines[node.lineno - 1 : end_ln])
                            rows.append({
                                "prompt": f"Q:PyRepo:Write `{node.name}`: {doc.splitlines()[0]}\n```python\n",
                                "completion": f"{fn_src}\n```",
                                "source": f"ast_verified:{py_file.name}",
                            })
                            if len(rows) >= int(mbpp_limit) + int(workspace_limit):
                                break
    return rows


def record_verified_patch_replay(
    state_dir: Path,
    *,
    task_id: str,
    prompt: str,
    verified_diff: str,
) -> Path:
    """Persist a worktree-verified `(prompt -> diff)` training pair for self-play (#505)."""
    s_dir = Path(state_dir)
    s_dir.mkdir(parents=True, exist_ok=True)
    replay_path = s_dir / "verified_patch_replay.jsonl"
    rec_hash = hashlib.sha256(f"{task_id}:{verified_diff}".encode("utf-8")).hexdigest()[:16]

    existing_hashes = set()
    if replay_path.is_file():
        for line in replay_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    existing_hashes.add(json.loads(line).get("patch_hash"))
                except Exception:
                    pass

    if rec_hash not in existing_hashes and verified_diff.strip():
        entry = {
            "task_id": str(task_id),
            "patch_hash": rec_hash,
            "prompt": str(prompt),
            "completion": str(verified_diff),
        }
        with replay_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=True) + "\n")
    return replay_path


def load_verified_patch_replay_rows(state_dir: Path, *, limit: int = 30) -> List[Dict[str, str]]:
    """Load worktree-verified patch pairs from `verified_patch_replay.jsonl` (#505)."""
    replay_path = Path(state_dir) / "verified_patch_replay.jsonl"
    if not replay_path.is_file():
        return []
    out: List[Dict[str, str]] = []
    for line in replay_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if row.get("prompt") and row.get("completion"):
                out.append({
                    "prompt": str(row["prompt"]),
                    "completion": str(row["completion"]),
                    "source": "verified_patch_replay",
                })
        except Exception:
            continue
    return out[-int(limit) :]
