"""On-disk SME Knowledge Shard Retriever (SQLite FTS5 with pure-Python BM25 fallback).

Indexes `subject_packs/*/train.jsonl` (never `reserved_final.jsonl`), verified patch
replays, and AST-extracted Python functions on disk with ~0 idle RAM, enabling a compact
decision backbone (`7.5M` / `37.5M` BPE) to look up SME data on demand.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Sequence


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class SMEShardRetriever:
    """Disk-backed FTS5/BM25 retriever over SME knowledge shards."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fts5_enabled = self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> bool:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sme_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    shard_id TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    source TEXT NOT NULL
                )
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS sme_fts
                    USING fts5(shard_id, record_id, title, body, content='sme_records', content_rowid='id')
                    """
                )
                return True
            except sqlite3.OperationalError:
                return False

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sme_records")
            if self._fts5_enabled:
                conn.execute("INSERT INTO sme_fts(sme_fts) VALUES('rebuild')")

    def add_records(self, records: Sequence[Dict[str, str]]) -> int:
        if not records:
            return 0
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO sme_records (shard_id, record_id, title, body, source) VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        str(r["shard_id"]),
                        str(r["record_id"]),
                        str(r["title"]),
                        str(r["body"]),
                        str(r.get("source", "unknown")),
                    )
                    for r in records
                ],
            )
            if self._fts5_enabled:
                conn.execute("INSERT INTO sme_fts(sme_fts) VALUES('rebuild')")
        return len(records)

    def index_workspace(
        self,
        repo_root: Path,
        *,
        include_subject_packs: bool = True,
        include_python_ast: bool = True,
        include_patch_replay: bool = True,
        rebuild: bool = True,
    ) -> Dict[str, int]:
        """Index train-only subject packs, AST-parsed Python functions, and patch replays."""
        root = Path(repo_root)
        if rebuild:
            self.clear()

        records: List[Dict[str, str]] = []
        counts = {"subject_packs": 0, "python_ast": 0, "patch_replay": 0}

        if include_subject_packs:
            packs_dir = root / "subject_packs"
            if packs_dir.is_dir():
                for pdir in sorted(packs_dir.iterdir()):
                    train_file = pdir / "train.jsonl"
                    if not pdir.is_dir() or not train_file.is_file():
                        continue
                    for idx, line in enumerate(train_file.read_text(encoding="utf-8").splitlines()):
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        prompt = str(row.get("prompt", "")).strip()
                        target = str(row.get("target", row.get("completion", ""))).strip()
                        if not prompt:
                            continue
                        records.append(
                            {
                                "shard_id": pdir.name,
                                "record_id": f"{pdir.name}:{idx}",
                                "title": prompt[:120],
                                "body": f"{prompt}\nAnswer: {target}",
                                "source": f"subject_packs/{pdir.name}/train.jsonl",
                            }
                        )
                        counts["subject_packs"] += 1

        if include_python_ast:
            code_dir = root / "aix_zero"
            if code_dir.is_dir():
                for py_file in sorted(code_dir.glob("*.py")):
                    try:
                        src = py_file.read_text(encoding="utf-8")
                        tree = ast.parse(src)
                    except Exception:
                        continue
                    lines = src.splitlines()
                    for node in tree.body:
                        if isinstance(node, ast.FunctionDef):
                            doc = ast.get_docstring(node) or ""
                            end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                            if 3 <= (end_ln - node.lineno + 1) <= 160:
                                snippet = "\n".join(lines[node.lineno - 1 : min(end_ln, node.lineno + 14)])
                                records.append(
                                    {
                                        "shard_id": "PYTHON_AST_REPO",
                                        "record_id": f"{py_file.name}:{node.name}",
                                        "title": f"{node.name}: {doc.splitlines()[0] if doc else py_file.name}",
                                        "body": snippet,
                                        "source": f"aix_zero/{py_file.name}",
                                    }
                                )
                                counts["python_ast"] += 1

        if include_patch_replay:
            replay_file = root / "aix_zero/autopilot_state/verified_patch_replay.jsonl"
            if replay_file.is_file():
                for idx, line in enumerate(replay_file.read_text(encoding="utf-8").splitlines()):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    prompt = str(row.get("prompt", "")).strip()
                    comp = str(row.get("completion", "")).strip()
                    if prompt and comp:
                        records.append(
                            {
                                "shard_id": "VERIFIED_PATCH_REPLAY",
                                "record_id": f"patch:{idx}",
                                "title": prompt[:120],
                                "body": f"{prompt}\n{comp}",
                                "source": "verified_patch_replay.jsonl",
                            }
                        )
                        counts["patch_replay"] += 1

        self.add_records(records)
        return counts

    def count_records(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM sme_records").fetchone()
            return int(row[0]) if row else 0

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 3,
        shard_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query disk-backed SME shards using FTS5 BM25 (or pure-Python BM25 fallback)."""
        tokens = _tokenize(query_text)
        if not tokens or int(top_k) <= 0:
            return []

        if self._fts5_enabled:
            fts_query = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens[:16]))
            sql = (
                "SELECT r.shard_id, r.record_id, r.title, r.body, r.source, bm25(sme_fts) AS rank "
                "FROM sme_fts f JOIN sme_records r ON f.rowid = r.id "
                "WHERE sme_fts MATCH ?"
            )
            params: List[Any] = [fts_query]
            if shard_filter:
                sql += " AND r.shard_id = ?"
                params.append(str(shard_filter))
            sql += " ORDER BY rank LIMIT ?"
            params.append(int(top_k))
            try:
                with self._connect() as conn:
                    rows = conn.execute(sql, params).fetchall()
                if rows:
                    return [
                        {
                            "shard_id": r[0],
                            "record_id": r[1],
                            "title": r[2],
                            "body": r[3],
                            "source": r[4],
                            "score": round(-float(r[5]), 4),
                        }
                        for r in rows
                    ]
            except sqlite3.OperationalError:
                pass

        # Pure-Python BM25 fallback
        with self._connect() as conn:
            if shard_filter:
                all_rows = conn.execute(
                    "SELECT shard_id, record_id, title, body, source FROM sme_records WHERE shard_id = ?",
                    (str(shard_filter),),
                ).fetchall()
            else:
                all_rows = conn.execute(
                    "SELECT shard_id, record_id, title, body, source FROM sme_records"
                ).fetchall()

        if not all_rows:
            return []
        q_set = set(tokens)
        scored: List[Dict[str, Any]] = []
        for shard_id, record_id, title, body, source in all_rows:
            doc_toks = _tokenize(f"{title} {body}")
            overlap = sum(1 for t in doc_toks if t in q_set)
            if overlap == 0:
                continue
            score = overlap / math.sqrt(max(1, len(doc_toks)))
            scored.append(
                {
                    "shard_id": shard_id,
                    "record_id": record_id,
                    "title": title,
                    "body": body,
                    "source": source,
                    "score": round(score, 4),
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[: int(top_k)]


def format_retrieved_context(hits: Sequence[Dict[str, Any]], *, max_chars: int = 800) -> str:
    """Format top-k SME shard hits into a compact context block for prompt injection."""
    if not hits:
        return ""
    parts: List[str] = ["[SME_SHARD_CONTEXT]"]
    used = len(parts[0])
    for h in hits:
        entry = f"- ({h['shard_id']}/{h['record_id']}): {h['body']}"
        if used + len(entry) + 1 > int(max_chars):
            rem = int(max_chars) - used - 4
            if rem > 20:
                parts.append(entry[:rem] + "...")
            break
        parts.append(entry)
        used += len(entry) + 1
    parts.append("[/SME_SHARD_CONTEXT]")
    return "\n".join(parts)
