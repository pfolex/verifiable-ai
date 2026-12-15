"""On-disk SME Knowledge Shard Retriever (SQLite FTS5 with pure-Python BM25 fallback).

Indexes `subject_packs/*/train.jsonl` (never `reserved_final.jsonl`), verified patch
replays, and AST-extracted Python functions on disk with ~0 idle RAM, enabling a compact
decision backbone (`7.5M` / `37.5M` BPE) to look up SME data on demand.
"""

from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable, Dict, List, Optional, Sequence
import urllib.request


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _char_ngram_cosine(a: str, b: str, n: int = 3) -> float:
    sa = " ".join(a.lower().split())
    sb = " ".join(b.lower().split())
    if len(sa) < n or len(sb) < n:
        ta, tb = set(_tokenize(sa)), set(_tokenize(sb))
        return float(len(ta & tb)) / float(max(1, len(ta | tb)))
    ca = Counter(sa[i : i + n] for i in range(len(sa) - n + 1))
    cb = Counter(sb[i : i + n] for i in range(len(sb) - n + 1))
    dot = sum(v * cb[k] for k, v in ca.items() if k in cb)
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return float(dot) / max(1e-8, na * nb)


_DOMAIN_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "latency": ("rtt", "ms"),
    "derivative": ("calc", "slope"),
    "gradient": ("grad", "sgd"),
    "consensus": ("raft", "quorum"),
    "cipher": ("rsa", "hmac", "aes"),
    "dna": ("codon", "kmer", "bp"),
}


def expand_query_synonyms(tokens: Sequence[str]) -> List[str]:
    """Expand technical query tokens with bounded domain synonyms (#661)."""
    out = list(tokens)
    seen = set(out)
    for tok in tokens:
        for syn in _DOMAIN_SYNONYMS.get(tok, ()):
            if syn not in seen:
                out.append(syn)
                seen.add(syn)
    return out


class SMEShardRetriever:
    """Disk-backed FTS5/BM25 retriever over SME knowledge shards."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fts5_enabled = self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sme_embeddings (
                    record_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    vec_json TEXT NOT NULL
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

    def record_verified_memory(
        self,
        query_text: str,
        evidence: str,
        answer: str,
        *,
        shard_id: str = "VERIFIED_MEMORY",
        verification_method: str = "verified",
        source_shards: Sequence[str] = (),
        supersede_conflicts: bool = True,
        confidence: float = 1.0,
    ) -> str:
        """Persist a verified `(query, evidence, answer)` deduction with dedup, provenance, and conflict superseding (#534, #537, #556)."""
        from datetime import datetime, timezone

        norm_q = " ".join(str(query_text).lower().split())
        q_hash = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()[:8]
        a_hash = hashlib.sha256(f"{norm_q}|{str(answer).strip()}".encode("utf-8")).hexdigest()[:8]
        rec_id = f"mem:{q_hash}:{a_hash}"
        shard_s = str(shard_id)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT body FROM sme_records WHERE shard_id = ? AND record_id = ? LIMIT 1",
                (shard_s, rec_id),
            ).fetchone()
            if existing is not None:
                # Confidence-weighted dedup (#624): keep/upgrade if new confidence >= old.
                old_conf = _extract_confidence(existing[0])
                new_conf = round(max(0.0, min(1.0, float(confidence))), 4)
                if old_conf is not None and new_conf <= old_conf:
                    return rec_id
            if supersede_conflicts:
                cur = conn.execute(
                    "DELETE FROM sme_records WHERE shard_id = ? AND record_id LIKE ? AND record_id != ?",
                    (shard_s, f"mem:{q_hash}:%", rec_id),
                )
                if cur.rowcount and self._fts5_enabled:
                    conn.execute("INSERT INTO sme_fts(sme_fts) VALUES('rebuild')")

        ts = datetime.now(timezone.utc).isoformat()
        prov = json.dumps(
            {
                "confidence": round(max(0.0, min(1.0, float(confidence))), 4),
                "verification_method": str(verification_method),
                "source_shards": [str(s) for s in source_shards],
                "created_at": ts,
            },
            sort_keys=True,
        )
        self.add_records(
            [
                {
                    "shard_id": shard_s,
                    "record_id": rec_id,
                    "title": str(query_text)[:120],
                    "body": f"Query: {query_text}\nEvidence: {evidence}\nVerified Answer: {answer}\nProvenance: {prov}",
                    "source": "verified_memory_writeback",
                }
            ]
        )
        return rec_id

    def import_jsonl(self, jsonl_path: Path, *, shard_id: Optional[str] = None) -> int:
        """Ingest a `.jsonl` knowledge shard into SQLite FTS5 (#555)."""
        path = Path(jsonl_path)
        records: List[Dict[str, str]] = []
        default_shard = str(shard_id or path.stem.upper())
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            title = str(row.get("title") or row.get("prompt") or f"entry_{idx}")[:120]
            body = str(
                row.get("body")
                or row.get("text")
                or (f"{row.get('prompt', '')}\n{row.get('completion', '')}".strip())
            )
            records.append(
                {
                    "shard_id": str(row.get("shard_id") or default_shard),
                    "record_id": str(row.get("record_id") or f"imp:{idx}"),
                    "title": title,
                    "body": body,
                    "source": str(row.get("source") or f"jsonl:{path.name}"),
                }
            )
        return self.add_records(records)

    def stats(self) -> Dict[str, Any]:
        """Return per-shard record counts, FTS5 status, and SQLite DB size (#571)."""
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT shard_id, COUNT(*) FROM sme_records GROUP BY shard_id ORDER BY COUNT(*) DESC"
            ).fetchall()
        shards = {str(r[0]): int(r[1]) for r in rows}
        return {
            "db_path": str(self.db_path),
            "db_bytes": db_bytes,
            "fts5_enabled": self._fts5_enabled,
            "total_records": sum(shards.values()),
            "shards": shards,
        }

    def compact(self, *, max_records: Optional[int] = None) -> Dict[str, Any]:
        """Deduplicate, optionally cap record count, rebuild FTS5, and VACUUM (#544)."""
        bytes_before = self.db_path.stat().st_size if self.db_path.exists() else 0
        with self._connect() as conn:
            records_before = int(conn.execute("SELECT COUNT(*) FROM sme_records").fetchone()[0])
            conn.execute(
                "DELETE FROM sme_records WHERE id NOT IN "
                "(SELECT MAX(id) FROM sme_records GROUP BY shard_id, record_id)"
            )
            if max_records is not None and int(max_records) >= 0:
                conn.execute(
                    "DELETE FROM sme_records WHERE id NOT IN "
                    "(SELECT id FROM sme_records ORDER BY id DESC LIMIT ?)",
                    (int(max_records),),
                )
            if self._fts5_enabled:
                conn.execute("INSERT INTO sme_fts(sme_fts) VALUES('rebuild')")
            records_after = int(conn.execute("SELECT COUNT(*) FROM sme_records").fetchone()[0])
        with self._connect() as conn:
            conn.isolation_level = None
            conn.execute("VACUUM")
        bytes_after = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "records_before": records_before,
            "records_after": records_after,
            "removed": max(0, records_before - records_after),
            "bytes_before": bytes_before,
            "bytes_after": bytes_after,
        }

    def prune_stale_memory(
        self,
        *,
        min_confidence: float = 0.5,
        shard_id: str = "VERIFIED_MEMORY",
    ) -> int:
        """Delete verified-memory entries below `min_confidence` or duplicate normalized titles (#624)."""
        thresh = float(min_confidence)
        removed_ids: List[int] = []
        seen_norm_titles: Dict[str, Tuple[int, float]] = {}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, body FROM sme_records WHERE shard_id = ? ORDER BY id DESC",
                (str(shard_id),),
            ).fetchall()
            for row_id, title, body in rows:
                conf = _extract_confidence(body)
                if conf is not None and conf < thresh:
                    removed_ids.append(int(row_id))
                    continue
                norm_title = " ".join(str(title or "").lower().split())
                eff_conf = conf if conf is not None else 1.0
                if norm_title in seen_norm_titles:
                    prev_id, prev_conf = seen_norm_titles[norm_title]
                    if eff_conf <= prev_conf:
                        removed_ids.append(int(row_id))
                    else:
                        removed_ids.append(prev_id)
                        seen_norm_titles[norm_title] = (int(row_id), eff_conf)
                else:
                    seen_norm_titles[norm_title] = (int(row_id), eff_conf)
            if removed_ids:
                placeholders = ",".join("?" for _ in removed_ids)
                conn.execute(f"DELETE FROM sme_records WHERE id IN ({placeholders})", removed_ids)
                if self._fts5_enabled:
                    conn.execute("INSERT INTO sme_fts(sme_fts) VALUES('rebuild')")
        return len(removed_ids)

    def vacuum_if_needed(self, *, max_freelist_ratio: float = 0.15) -> bool:
        """Run VACUUM only when SQLite freelist pages exceed `max_freelist_ratio` (#677)."""
        with self._connect() as conn:
            page_cnt = int(conn.execute("PRAGMA page_count").fetchone()[0])
            free_cnt = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        if page_cnt <= 0 or (free_cnt / float(page_cnt)) <= float(max_freelist_ratio):
            return False
        with self._connect() as conn:
            conn.isolation_level = None
            conn.execute("VACUUM")
        return True

    def deduplicate_all_shards(self) -> int:
        """Remove duplicate `(shard_id, record_id)` rows across all shards and rebuild FTS5 (#738)."""
        with self._connect() as conn:
            before = int(conn.execute("SELECT COUNT(*) FROM sme_records").fetchone()[0])
            conn.execute(
                "DELETE FROM sme_records WHERE id NOT IN "
                "(SELECT MAX(id) FROM sme_records GROUP BY shard_id, record_id)"
            )
            after = int(conn.execute("SELECT COUNT(*) FROM sme_records").fetchone()[0])
            removed = max(0, before - after)
            if removed and self._fts5_enabled:
                conn.execute("INSERT INTO sme_fts(sme_fts) VALUES('rebuild')")
        return removed

    def compact_all_shards(self) -> Dict[str, int]:
        """Deduplicate records, checkpoint WAL, and VACUUM SQLite shards (#760)."""
        removed = self.deduplicate_all_shards()
        with self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("VACUUM")
        return {"deduplicated": removed, "vacuumed": 1}

    def estimate_sqlite_shard_disk_mb(self) -> Dict[str, float]:
        """Report SQLite shard database + WAL disk footprint in MiB (#791)."""
        mib = 1024.0 * 1024.0
        main_b = self.db_path.stat().st_size if self.db_path.is_file() else 0
        wal_p = Path(f"{self.db_path}-wal")
        wal_b = wal_p.stat().st_size if wal_p.is_file() else 0
        return {
            "db_mb": round(main_b / mib, 4),
            "wal_mb": round(wal_b / mib, 4),
            "total_disk_mb": round((main_b + wal_b) / mib, 4),
        }

    def estimate_shard_compression_ratio(self) -> Dict[str, float]:
        """Compare raw fact text bytes against SQLite+WAL disk bytes (#831)."""
        with self._connect() as conn:
            raw_b = int(
                conn.execute(
                    "SELECT COALESCE(SUM(LENGTH(title) + LENGTH(body) + LENGTH(shard_id)), 0) FROM sme_records"
                ).fetchone()[0]
            )
        disk_b = max(1, int(self.estimate_sqlite_shard_disk_mb()["total_disk_mb"] * 1024.0 * 1024.0))
        return {
            "raw_text_bytes": float(raw_b),
            "disk_bytes": float(disk_b),
            "raw_to_disk_ratio": round(raw_b / float(disk_b), 4),
        }

    def index_aix_codebase_shards(self, repo_root: Path, *, max_files: int = 80) -> Dict[str, int]:
        """AST-index `aix_zero/*.py` architecture, functions, and perf anti-patterns into SME shards (#784)."""
        import ast

        root = Path(repo_root)
        aix_dir = root / "aix_zero"
        if not aix_dir.is_dir():
            return {"files_indexed": 0, "records_added": 0, "findings": 0}
        records: List[Dict[str, str]] = []
        findings = 0
        files = sorted(aix_dir.glob("*.py"))[: max(1, int(max_files))]
        for py_path in files:
            src = py_path.read_text(encoding="utf-8", errors="replace")
            rel = str(py_path.relative_to(root))
            n_lines = len(src.splitlines())
            funcs: List[str] = []
            try:
                tree = ast.parse(src)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        funcs.append(node.name)
            except SyntaxError:
                pass
            records.append(
                {
                    "shard_id": "codebase_arch",
                    "record_id": f"arch_{py_path.stem}",
                    "title": f"{rel} ({n_lines} lines)",
                    "body": f"Module {rel}: {len(funcs)} functions ({', '.join(funcs[:12])}).",
                    "source": "codebase_ast",
                }
            )
            hints: List[str] = []
            if any(ln.lstrip().startswith("@torch.no_grad()") for ln in src.splitlines()):
                hints.append("replace @torch.no_grad() with @torch.inference_mode() for lower CPU overhead")
            if ".contiguous()" in src and ".is_contiguous()" not in src:
                hints.append("guard .contiguous() with .is_contiguous() to avoid redundant copies")
            if "sqlite3.connect(" in src and "journal_mode=WAL" not in src:
                hints.append("enable PRAGMA journal_mode=WAL and synchronous=NORMAL for faster SQLite I/O")
            if ("re.search(" in src or "re.findall(" in src) and "re.compile(" not in src:
                hints.append("precompile regexes with re.compile() outside hot functions (#811)")
            if hints:
                findings += len(hints)
                records.append(
                    {
                        "shard_id": "codebase_perf",
                        "record_id": f"perf_{py_path.stem}",
                        "title": f"Perf opportunities in {rel}",
                        "body": "; ".join(hints),
                        "source": "codebase_ast",
                    }
                )
        added = self.add_records(records)
        return {"files_indexed": len(files), "records_added": added, "findings": findings}

    def prune_old_records(self, *, max_per_shard: int = 200) -> int:
        """Keep at most `max_per_shard` newest records per `shard_id` (#687)."""
        cap = max(1, int(max_per_shard))
        removed = 0
        with self._connect() as conn:
            shards = [r[0] for r in conn.execute("SELECT DISTINCT shard_id FROM sme_records").fetchall()]
            for sid in shards:
                cur = conn.execute(
                    "DELETE FROM sme_records WHERE shard_id = ? AND id NOT IN "
                    "(SELECT id FROM sme_records WHERE shard_id = ? ORDER BY id DESC LIMIT ?)",
                    (sid, sid, cap),
                )
                removed += int(cur.rowcount or 0)
            if removed and self._fts5_enabled:
                conn.execute("INSERT INTO sme_fts(sme_fts) VALUES('rebuild')")
        return removed

    def compact_all_shards(self) -> Dict[str, int]:
        """Deduplicate records, checkpoint WAL, and VACUUM SQLite shards (#760)."""
        removed = self.deduplicate_all_shards()
        with self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("VACUUM")
        return {"deduplicated": removed, "vacuumed": 1}

    def estimate_sqlite_shard_disk_mb(self) -> Dict[str, float]:
        """Report SQLite shard database + WAL disk footprint in MiB (#791)."""
        mib = 1024.0 * 1024.0
        main_b = self.db_path.stat().st_size if self.db_path.is_file() else 0
        wal_p = Path(f"{self.db_path}-wal")
        wal_b = wal_p.stat().st_size if wal_p.is_file() else 0
        return {
            "db_mb": round(main_b / mib, 4),
            "wal_mb": round(wal_b / mib, 4),
            "total_disk_mb": round((main_b + wal_b) / mib, 4),
        }

    def estimate_shard_compression_ratio(self) -> Dict[str, float]:
        """Compare raw fact text bytes against SQLite+WAL disk bytes (#831)."""
        with self._connect() as conn:
            raw_b = int(
                conn.execute(
                    "SELECT COALESCE(SUM(LENGTH(title) + LENGTH(body) + LENGTH(shard_id)), 0) FROM sme_records"
                ).fetchone()[0]
            )
        disk_b = max(1, int(self.estimate_sqlite_shard_disk_mb()["total_disk_mb"] * 1024.0 * 1024.0))
        return {
            "raw_text_bytes": float(raw_b),
            "disk_bytes": float(disk_b),
            "raw_to_disk_ratio": round(raw_b / float(disk_b), 4),
        }

    def index_aix_codebase_shards(self, repo_root: Path, *, max_files: int = 80) -> Dict[str, int]:
        """AST-index `aix_zero/*.py` architecture, functions, and perf anti-patterns into SME shards (#784)."""
        import ast

        root = Path(repo_root)
        aix_dir = root / "aix_zero"
        if not aix_dir.is_dir():
            return {"files_indexed": 0, "records_added": 0, "findings": 0}
        records: List[Dict[str, str]] = []
        findings = 0
        files = sorted(aix_dir.glob("*.py"))[: max(1, int(max_files))]
        for py_path in files:
            src = py_path.read_text(encoding="utf-8", errors="replace")
            rel = str(py_path.relative_to(root))
            n_lines = len(src.splitlines())
            funcs: List[str] = []
            try:
                tree = ast.parse(src)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        funcs.append(node.name)
            except SyntaxError:
                pass
            records.append(
                {
                    "shard_id": "codebase_arch",
                    "record_id": f"arch_{py_path.stem}",
                    "title": f"{rel} ({n_lines} lines)",
                    "body": f"Module {rel}: {len(funcs)} functions ({', '.join(funcs[:12])}).",
                    "source": "codebase_ast",
                }
            )
            hints: List[str] = []
            if any(ln.lstrip().startswith("@torch.no_grad()") for ln in src.splitlines()):
                hints.append("replace @torch.no_grad() with @torch.inference_mode() for lower CPU overhead")
            if ".contiguous()" in src and ".is_contiguous()" not in src:
                hints.append("guard .contiguous() with .is_contiguous() to avoid redundant copies")
            if "sqlite3.connect(" in src and "journal_mode=WAL" not in src:
                hints.append("enable PRAGMA journal_mode=WAL and synchronous=NORMAL for faster SQLite I/O")
            if ("re.search(" in src or "re.findall(" in src) and "re.compile(" not in src:
                hints.append("precompile regexes with re.compile() outside hot functions (#811)")
            if hints:
                findings += len(hints)
                records.append(
                    {
                        "shard_id": "codebase_perf",
                        "record_id": f"perf_{py_path.stem}",
                        "title": f"Perf opportunities in {rel}",
                        "body": "; ".join(hints),
                        "source": "codebase_ast",
                    }
                )
        added = self.add_records(records)
        return {"files_indexed": len(files), "records_added": added, "findings": findings}

    def list_disciplines(self) -> List[str]:
        """Return atlas discipline names extracted from `atlas_<disc>` shard IDs (#691)."""
        return [s[len("atlas_") :] for s in self.list_shards() if s.startswith("atlas_")]

    def export_jsonl(self, out_path: Path, *, shard_id: Optional[str] = None) -> int:
        """Export SME shard records to a portable JSONL file (#691)."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            if shard_id is not None:
                rows = conn.execute(
                    "SELECT shard_id, record_id, title, body, source FROM sme_records WHERE shard_id = ? ORDER BY id",
                    (str(shard_id),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT shard_id, record_id, title, body, source FROM sme_records ORDER BY id"
                ).fetchall()
        with out.open("w", encoding="utf-8") as f:
            for sid, rid, title, body, src in rows:
                f.write(
                    json.dumps(
                        {"shard_id": sid, "record_id": rid, "title": title, "body": body, "source": src},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return len(rows)

    def list_shards(self) -> List[str]:
        """Return distinct `shard_id` bins currently indexed in the SQLite store (#607)."""
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT shard_id FROM sme_records ORDER BY shard_id").fetchall()
        return [str(r[0]) for r in rows]

    def list_shard_counts(self) -> Dict[str, int]:
        """Return per-shard record counts ordered by `shard_id` (#671)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT shard_id, COUNT(*) FROM sme_records GROUP BY shard_id ORDER BY shard_id"
            ).fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 3,
        shard_filter: Optional[str] = None,
        shard_filters: Optional[Sequence[str]] = None,
        rerank: bool = True,
        candidate_multiplier: int = 3,
        min_confidence: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Query disk-backed SME shards using FTS5 BM25 + optional char-ngram cosine reranker (#541, #607, #661)."""
        tokens = expand_query_synonyms(_tokenize(query_text))
        if not tokens or int(top_k) <= 0:
            return []

        active_filters: List[str] = []
        if shard_filter:
            active_filters.append(str(shard_filter))
        if shard_filters:
            active_filters.extend(str(s) for s in shard_filters if str(s))

        fetch_k = int(top_k) * max(1, int(candidate_multiplier)) if rerank else int(top_k)
        candidates: List[Dict[str, Any]] = []

        if self._fts5_enabled:
            fts_query = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens[:16]))
            sql = (
                "SELECT r.shard_id, r.record_id, r.title, r.body, r.source, bm25(sme_fts) AS rank "
                "FROM sme_fts f JOIN sme_records r ON f.rowid = r.id "
                "WHERE sme_fts MATCH ?"
            )
            params: List[Any] = [fts_query]
            if active_filters:
                placeholders = ",".join("?" for _ in active_filters)
                sql += f" AND r.shard_id IN ({placeholders})"
                params.extend(active_filters)
            sql += " ORDER BY rank LIMIT ?"
            params.append(fetch_k)
            try:
                with self._connect() as conn:
                    rows = conn.execute(sql, params).fetchall()
                if rows:
                    candidates = [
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

        if not candidates:
            # Pure-Python BM25 fallback
            with self._connect() as conn:
                if active_filters:
                    placeholders = ",".join("?" for _ in active_filters)
                    all_rows = conn.execute(
                        f"SELECT shard_id, record_id, title, body, source FROM sme_records WHERE shard_id IN ({placeholders})",
                        active_filters,
                    ).fetchall()
                else:
                    all_rows = conn.execute(
                        "SELECT shard_id, record_id, title, body, source FROM sme_records"
                    ).fetchall()

            if not all_rows:
                return []
            q_set = set(tokens)
            for shard_id, record_id, title, body, source in all_rows:
                doc_toks = _tokenize(f"{title} {body}")
                overlap = sum(1 for t in doc_toks if t in q_set)
                if overlap == 0:
                    continue
                score = overlap / math.sqrt(max(1, len(doc_toks)))
                candidates.append(
                    {
                        "shard_id": shard_id,
                        "record_id": record_id,
                        "title": title,
                        "body": body,
                        "source": source,
                        "score": round(score, 4),
                    }
                )
            candidates.sort(key=lambda x: x["score"], reverse=True)
            candidates = candidates[:fetch_k]

        if min_confidence is not None:
            filtered: List[Dict[str, Any]] = []
            thresh = float(min_confidence)
            for c in candidates:
                conf = 1.0
                body = str(c.get("body", ""))
                if "\nProvenance: " in body:
                    try:
                        prov = json.loads(body.split("\nProvenance: ", 1)[1].splitlines()[0])
                        if "confidence" in prov:
                            conf = float(prov["confidence"])
                    except Exception:
                        pass
                if conf >= thresh:
                    c["confidence"] = conf
                    filtered.append(c)
            candidates = filtered

        if rerank and candidates:
            max_bm = max(abs(float(c["score"])) for c in candidates) or 1.0
            q_toks = _tokenize(query_text)
            q_bigrams = {f"{q_toks[i]} {q_toks[i + 1]}" for i in range(len(q_toks) - 1)}
            for c in candidates:
                bm_norm = max(0.0, float(c["score"])) / max_bm
                doc_text = f"{c['title']} {c['body']}"
                ng_cos = _char_ngram_cosine(query_text, doc_text)
                phrase_boost = 0.0
                if q_bigrams:
                    doc_low = " ".join(_tokenize(doc_text))
                    hits_bg = sum(1 for bg in q_bigrams if bg in doc_low)
                    phrase_boost = min(1.0, hits_bg / max(1, len(q_bigrams)))
                conf_w = _extract_confidence(str(c.get("body", "")))
                conf_mult = 0.85 + 0.15 * (conf_w if conf_w is not None else 1.0)
                c["rerank_score"] = round((0.48 * bm_norm + 0.37 * ng_cos + 0.15 * phrase_boost) * conf_mult, 4)
            candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        return candidates[: int(top_k)]

    def query_routed(
        self,
        query_text: str,
        *,
        top_k: int = 3,
        rerank: bool = True,
        min_confidence: Optional[float] = None,
        max_per_shard: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Route `query_text` to matching domain bins first; fall back to all shards if empty (#607, #651)."""
        available = self.list_shards()
        routed_bins = route_query_to_bins(query_text, available)
        fetch_k = int(top_k) * 3 if max_per_shard is not None and len(routed_bins) > 1 else int(top_k)
        hits = self.query(
            query_text,
            top_k=fetch_k,
            shard_filters=(routed_bins if routed_bins else None),
            rerank=rerank,
            min_confidence=min_confidence,
        )
        if not hits and routed_bins:
            hits = self.query(
                query_text,
                top_k=fetch_k,
                rerank=rerank,
                min_confidence=min_confidence,
            )
            routed_bins = []
        if max_per_shard is not None and int(max_per_shard) > 0 and hits:
            cap = int(max_per_shard)
            counts: Dict[str, int] = {}
            diverse: List[Dict[str, Any]] = []
            for h in hits:
                sid = str(h.get("shard_id", ""))
                if counts.get(sid, 0) < cap:
                    diverse.append(h)
                    counts[sid] = counts.get(sid, 0) + 1
                    if len(diverse) >= int(top_k):
                        break
            hits = diverse
        return {"routed_bins": routed_bins, "hits": hits[: int(top_k)]}

    def search_by_discipline(
        self,
        discipline: str,
        query_text: str,
        *,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Query `atlas_<discipline>` directly, falling back to `query_routed` if empty (#681)."""
        shard = f"atlas_{str(discipline).strip().lower()}"
        hits = self.query(query_text, top_k=int(top_k), shard_filters=[shard], rerank=True)
        if not hits:
            hits = self.query_routed(query_text, top_k=int(top_k))["hits"]
        return hits

    def batch_query_routed(
        self,
        queries: Sequence[str],
        *,
        top_k: int = 3,
        rerank: bool = True,
    ) -> List[Dict[str, Any]]:
        """Route and execute a batch of queries, caching `list_shards()` once (#701)."""
        available = self.list_shards()
        results: List[Dict[str, Any]] = []
        for q_text in queries:
            routed_bins = route_query_to_bins(q_text, available)
            hits = self.query(
                q_text,
                top_k=int(top_k),
                shard_filters=(routed_bins if routed_bins else None),
                rerank=rerank,
            )
            if not hits and routed_bins:
                hits = self.query(q_text, top_k=int(top_k), rerank=rerank)
                routed_bins = []
            results.append({"query": q_text, "routed_bins": routed_bins, "hits": hits})
        return results

    def query_with_context_pack(
        self,
        query_text: str,
        tokenizer: Any,
        *,
        max_prompt_tokens: int = 512,
        top_k: int = 4,
    ) -> Dict[str, Any]:
        """Route `query_text`, retrieve `top_k` hits, and pack within `max_prompt_tokens` (#731)."""
        routed = self.query_routed(query_text, top_k=int(top_k))
        ctx, lines = pack_context_shards(
            routed["hits"],
            tokenizer,
            max_prompt_tokens=int(max_prompt_tokens),
            query_text=query_text,
        )
        return {
            "routed_bins": routed["routed_bins"],
            "hits": routed["hits"],
            "context": ctx,
            "context_lines": lines,
        }


_DOMAIN_BIN_KEYWORDS: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (("python", "ast", "code", "bug", "syntax", "repair", "def", "function", "operator"), ("code_ast", "py")),
    (("sql", "table", "sum", "max", "min", "count", "where", "having", "join"), ("sql", "data")),
    (("physics", "newton", "force", "power", "watt", "volt", "ohm", "velocity", "mass", "energy", "momentum"), ("physics", "phys")),
    (("finance", "profit", "margin", "cost", "price", "revenue", "tax", "roi", "burn", "break_even"), ("finance", "fin")),
    (("dag", "depend", "ready", "blocked", "rate", "quorum", "sla", "disk", "port", "replica"), ("dag", "systems")),
    (("json", "csv", "yaml", "parse", "header", "log", "extract"), ("json", "parse", "structured")),
    (("complexity", "big-o", "algorithm", "sort", "bfs", "bst", "hash", "log"), ("complexity", "algo")),
    (("regex", "pattern", "match", "acl", "allow", "deny", "token", "security", "cidr"), ("regex", "sec")),
    (("calculus", "derivative", "integral", "slope", "tangent", "gradient", "poly", "df/dx"), ("math_calculus",)),
    (("probability", "stats", "mean", "variance", "bayes", "expected", "odds", "median"), ("prob", "stat")),
    (("http", "tcp", "dns", "tls", "mtu", "rtt", "bandwidth", "nat", "networking", "ttl"), ("net", "http")),
    (("cli", "devops", "docker", "pod", "kubernetes", "cron", "git", "exit_code", "inode"), ("cli", "devops")),
    (("matrix", "dot_product", "eigen", "det", "transpose", "vector", "norm", "linear_algebra", "rank"), ("linear_algebra", "linalg")),
    (("graph", "edge", "vertex", "shortest_path", "mst", "toposort", "scc", "bipartite", "degree"), ("graph_theory", "graph")),
    (("compiler", "ssa", "ir", "register", "bytecode", "lex", "cfg", "inline", "dead_code"), ("compilers_ir", "compiler")),
    (("distributed", "raft", "paxos", "shard", "vector_clock", "gossip", "lease", "consensus", "partition"), ("distributed_systems",)),
    (("kernel", "page_offset", "tlb", "inode", "scheduler", "syscall", "mutex", "virtual_memory", "swap"), ("operating_systems",)),
    (("btree", "wal", "mvcc", "vacuum", "lsn", "database", "bloom", "databases_indexing"), ("databases_indexing",)),
    (("rsa", "hmac", "nonce", "caesar", "cipher", "crypto", "cryptography", "modular", "gcm"), ("cryptography_math",)),
    (("euler", "newton_step", "simpson", "bisection", "finite_diff", "numerical", "interpolation"), ("numerical_methods",)),
    (("sgd", "epoch", "warmup", "hinge", "cross_ent", "f1_num", "machine_learning", "grad_clip"), ("machine_learning",)),
    (("nyquist", "fft", "snr", "fir", "signal_processing", "alias_freq", "hop_count"), ("signal_processing",)),
    (("pid", "setpoint", "overshoot", "damping", "control_systems", "plant_gain"), ("control_systems",)),
    (("codon", "kmer", "gc_content", "hamming_dist", "bioinformatics", "exon", "contig"), ("bioinformatics",)),
    (("qubit", "hadamard", "cnot", "bell_state", "quantum", "bloch", "superposition"), ("quantum_computing",)),
    (("kinematics", "jacobian", "end_effector", "torque", "robotics", "dof", "servo"), ("robotics_kinematics",)),
    (("shannon", "entropy_bits", "huffman", "channel_cap", "kl_div", "information_theory", "mutual_info"), ("information_theory",)),
    (("convex_hull", "shoelace", "voronoi", "barycentric", "polygon_area", "comp_geometry"), ("comp_geometry",)),
    (("adc", "pwm", "uart", "spi", "i2c", "gpio", "embedded", "watchdog", "sram"), ("embedded_iot",)),
    (("pcm", "midi", "acoustics", "reverb", "spl", "bitrate", "stereo_kb"), ("audio_acoustics",)),
    (("optics", "photonics", "focal", "aperture", "refract", "photon", "grating"), ("optics_photonics",)),
    (("thermo", "thermodynamics", "carnot", "latent_heat", "kelvin", "ideal_pv", "conduction"), ("thermodynamics",)),
    (("orbital", "delta_v", "apogee", "perigee", "aerospace", "thrust", "kepler"), ("aerospace_orbital",)),
    (("stoich", "molar", "avogadro", "chemistry", "ph_val", "titration", "enthalpy"), ("chemistry_stoich",)),
    (("parsec", "luminosity", "redshift", "astronomy", "hubble", "magnitude", "perihelion"), ("astronomy_astro",)),
    (("gdp", "inflation", "macro", "elasticity", "cpi", "economics", "multiplier"), ("economics_macro",)),
    (("seismic", "geology", "fault_slip", "magma", "aquifer", "strata"), ("geology_earth",)),
    (("youngs_mod", "tensile", "alloy", "ductility", "materials_sci", "yield_stress"), ("materials_sci",)),
    (("nash", "minimax", "game_theory", "pareto", "shapley", "payoff"), ("game_theory",)),
    (("xor_gate", "nand_gate", "half_adder", "logic_boolean", "de_morgan", "truth_rows"), ("logic_boolean",)),
    (("codegen", "reloc", "plt_stubs", "got_entries", "reg_alloc", "compiler_codegen"), ("compiler_codegen",)),
    (("simplex", "slack_var", "dual_bound", "linear_programming", "shadow_val"), ("linear_programming",)),
    (("iir", "notch_q", "stopband", "decimate", "signal_filtering", "passband"), ("signal_filtering",)),
    (("ec2", "s3_gb", "autoscale", "egress", "cloud_infra", "k8s_pods", "vcpu"), ("cloud_infra",)),
    (("gcd_euclid", "lcm_pair", "totient", "coprime", "number_theory"), ("number_theory",)),
    (("ncr_2", "npr_2", "catalan", "stirling", "combinatorics", "derange"), ("combinatorics",)),
    (("dfa_states", "nfa_eps", "kleene", "regex_automata", "lookahead_ok"), ("regex_automata",)),
    (("row_num", "dense_rank", "lag_diff", "ntile_4", "sql_window_fns", "running_sum"), ("sql_window_fns",)),
    (("dijkstra", "bellman", "floyd", "kruskal", "max_flow", "graph_algorithms"), ("graph_algorithms",)),
    (("knapsack", "coin_ways", "edit_dist", "rod_cut", "dp_optimization", "subset_sum"), ("dp_optimization",)),
    (("kmp_lps", "rabin_karp", "rolling_hash", "trie_nodes", "string_algorithms"), ("string_algorithms",)),
    (("popcount", "bit_shift", "gray_code", "lsb_val", "bit_manipulation"), ("bit_manipulation",)),
    (("union_card", "inter_card", "power_set", "set_theory", "sym_diff"), ("set_theory",)),
    (("jacobian_dims", "hessian_entries", "frobenius", "matrix_calculus", "kron_dims"), ("matrix_calculus",)),
    (("littles_law", "erlang_load", "queueing_theory", "mm1_l", "service_rate"), ("queueing_theory",)),
    (("pbft_nodes", "byzantine_f", "view_change", "distributed_consensus", "paxos_quorum"), ("distributed_consensus",)),
    (("dfa_min", "nfa_powerset", "pda_stack", "automata_formal", "myhill_nerode"), ("automata_formal",)),
    (("newton_step", "simpson_rule", "horner_eval", "numerical_analysis", "bisection_err"), ("numerical_analysis",)),
    (("rsa_totient", "caesar_shift", "affine_enc", "xor_pad", "feistel_rounds", "elgamal_mask"), ("cryptography",)),
    (("const_fold", "dce_saved", "reg_color_k", "compiler_theory", "ssa_phi_cnt"), ("compiler_theory",)),
    (("rope_cache_mb", "lpt_speedup", "aix_self_optimize", "diff_scope_ok", "lora_flops"), ("aix_self_optimize",)),
    (("kv_fp32_mb", "kv_int8_mb", "kv_win_ratio", "kv_memory_math", "kv_1b_saved"), ("kv_memory_math",)),
    (("int4_weight_mb", "quantization_systems", "dequant_tile", "cblas_gflops", "pack_nibble"), ("quantization_systems",)),
    (("ci_wall_s", "ci_speedup", "lpt_straggler", "parallel_ci_scheduling", "wal_fsync_ms"), ("parallel_ci_scheduling",)),
    (("trace_filter", "replay_ratio", "self_distillation", "pass2_gain", "distill_steps"), ("self_distillation",)),
    (("draft_accept", "kv_rollback", "speculative_decoding", "spec_speedup", "draft_depth"), ("speculative_decoding",)),
    (("expert_balance", "topk_flops", "moe_routing_opt", "router_entropy", "aux_z_loss"), ("moe_routing_opt",)),
    (("hunk_count", "hunk_delta", "ast_patch_synthesis", "worktree_iso", "bench_gate"), ("ast_patch_synthesis",)),
    (("kv_q8_err", "kv_win_hit", "kv_compression_opt", "kv_ratio_8b", "win_stride"), ("kv_compression_opt",)),
    (("early_stop_ok", "vote_margin", "reasoning_budget_opt", "tier_deduce", "eff_tok_acc"), ("reasoning_budget_opt",)),
    (("alu_steps", "ground_ratio", "symbolic_verification", "tag_balance", "syntax_score"), ("symbolic_verification",)),
    (("simd_tile", "l1_fit_kb", "hardware_aware_kernels", "int4_unpack", "blas_gflops"), ("hardware_aware_kernels",)),
    (("enc_layers", "dec_layers", "aix_codebase_arch", "vocab_copy", "sme_shards"), ("aix_codebase_arch",)),
    (("infer_mode", "zero_copy", "py_perf_opt", "wal_pragma", "gil_avoid"), ("python_perf_opt",)),
    (("fn_lines", "cyclo_comp", "ast_refactoring", "dead_branch", "docstring_cov"), ("ast_refactoring",)),
    (("straggler_pct", "lpt_order", "ci_bottleneck_diagnosis", "smoke_budget", "warm_kernel"), ("ci_bottleneck_diagnosis",)),
    (("worktree_ms", "hunk_check", "auto_patch_verification", "rollback_ok", "pr_gated"), ("auto_patch_verification",)),
    (("round_delta", "trace_yield", "iterative_distill_opt", "kl_penalty", "replay_mix"), ("iterative_distill_opt",)),
    (("ctx_32b", "q8_ratio", "kv_streaming_32b", "headroom_tok", "tok_per_mb"), ("kv_streaming_32b",)),
    (("contig_guard", "zero_copy_ok", "tensor_memory_layout", "arena_reuse", "nibble_pack"), ("tensor_memory_layout",)),
    (("brier_score", "conf_gap", "self_eval_calibration", "abstain_prec", "ece_bins"), ("self_eval_calibration",)),
    (("subgoal_cnt", "dag_depth", "multi_step_planning", "crit_path", "slack_time"), ("multi_step_planning",)),
    (("ctx_64b", "q8_bytes_64b", "kv_streaming_64b", "stream_tok_s", "rope_64b"), ("kv_streaming_64b",)),
    (("forbid_chk", "hunk_scope", "code_patch_safety", "skip_zero_ok", "pr_audit"), ("code_patch_safety",)),
    (("ddp_allreduce", "grad_bucket", "distributed_training", "pipe_bubble", "sharded_opt"), ("distributed_training",)),
    (("gqa_ratio", "flash_tile", "attention_mechanisms", "sdpa_mem", "qk_dot"), ("attention_mechanisms",)),
    (("ctx_128b", "q8_bytes_128b", "kv_streaming_128b", "tok_s_128b", "rope_128b"), ("kv_streaming_128b",)),
    (("simd_width", "unroll_fac", "compiler_vectorization", "vec_lanes", "fma_ops"), ("compiler_vectorization",)),
    (("ctx_256b", "q8_bytes_256b", "kv_streaming_256b", "tok_s_256b", "rope_256b"), ("kv_streaming_256b",)),
    (("pruned_toks", "keep_ratio", "prompt_compression", "dedup_saved", "overlap_rm"), ("prompt_compression",)),
    (("k_cands", "tie_break", "verifier_reranking", "alu_bonus", "top1_gain"), ("verifier_reranking",)),
    (("shard_sz_mb", "num_shards", "checkpoint_sharding", "safetensor_b", "lazy_map"), ("checkpoint_sharding",)),
    (("ctx_512b", "q8_bytes_512b", "kv_streaming_512b", "tok_s_512b", "rope_512b"), ("kv_streaming_512b",)),
    (("tool_calls_n", "arg_bind", "tool_use_planning", "fallback_id", "step_cap"), ("tool_use_planning",)),
    (("ast_depth_n", "stmt_cnt", "code_synthesis_ast", "var_scope", "lint_clean"), ("code_synthesis_ast",)),
    (("mod_pow", "fermat_phi", "math_olympiad_nt", "legendre_sym", "diophantine"), ("math_olympiad_nt",)),
    (("crit_pass", "err_loc", "self_critique_loop", "format_fix", "alu_fix"), ("self_critique_loop",)),
    (("arena_kb", "slab_cnt", "memory_arena_opt", "frag_pct", "zero_alloc"), ("memory_arena_opt",)),
    (("moe_top2", "gate_logits", "sparse_moe_routing", "load_cv", "hot_bin"), ("sparse_moe_routing",)),
    (("jobs_n", "lpt_tail", "ci_parallel_scaling", "omp_pin", "quiet_log"), ("ci_parallel_scaling",)),
    (("ctx_1t", "q8_bytes_1t", "kv_streaming_1t", "tb_saved_1t", "rope_1t"), ("kv_streaming_1t",)),
    (("humaneval_ok", "gsm8k_acc", "opus_benchmark_eval", "gpqa_acc", "ifeval_fmt"), ("opus_benchmark_eval",)),
    (("rank_r", "merge_w", "lora_adapter_fusion", "zero_missing", "fp16_bin"), ("lora_adapter_fusion",)),
    (("delta_acc", "delta_ci_s", "self_history_tracking", "pass_streak", "hist_len"), ("self_history_tracking",)),
    (("ctx_2t", "q8_bytes_2t", "kv_streaming_2t", "tb_saved_2t", "rope_2t"), ("kv_streaming_2t",)),
    (("strip_tag", "int_div_ok", "alu_prefix_repair", "carry_step2", "alu_hit_pct"), ("alu_prefix_repair",)),
    (("k_rollouts", "tie_break_k", "best_of_k_rerank", "pass_at_k", "rerank_gain"), ("best_of_k_rerank",)),
    (("acc_before", "acc_after", "self_eval_metrics", "gain_delta", "strat_bins"), ("self_eval_metrics",)),
    (("bench_before", "bench_after", "closed_loop_bench", "pass_flip", "loop_gain"), ("closed_loop_bench",)),
    (("infer_mode_n", "regex_pre_n", "ast_hotpath_opt", "wall_saved_s", "speedup_x"), ("ast_hotpath_opt",)),
    (("ctx_4t", "fp32_tb_4t", "kv_streaming_4t", "q4_bytes_4t", "ratio_4t"), ("kv_streaming_4t",)),
    (("opus_gap", "gsm_exact", "opus_reasoning_eval", "humaneval_pass", "parity_pct"), ("opus_reasoning_eval",)),
    (("lhs_ok", "rhs_eq_pred", "alu_verify_rerank", "reject_bogus", "carry_match"), ("alu_verify_rerank",)),
    (("ctx_8t", "fp32_tb_8t", "kv_streaming_8t", "q4_bytes_8t", "ratio_8t"), ("kv_streaming_8t",)),
    (("audit_find_n", "slow_suite_n", "self_teach_curriculum", "curric_steps", "teach_score"), ("self_teach_curriculum",)),
    (("ast_valid", "swe_fix_pct", "opus_coding_parity", "humaneval_k", "parity_gap"), ("opus_coding_parity",)),
    (("ctx_op_ok", "ungrounded_pen", "step_provenance_check", "bogus_id_rej", "prov_score"), ("step_provenance_check",)),
    (("ctx_16t", "fp32_tb_16t", "kv_streaming_16t", "q4_bytes_16t", "ratio_16t"), ("kv_streaming_16t",)),
    (("audit_src_n", "teach_steps", "auto_teach_loop", "rollback_guard", "eff_ratio"), ("auto_teach_loop",)),
    (("step2_acc", "step3_acc", "opus_multistep_bench", "gsm_hard_ok", "opus_parity"), ("opus_multistep_bench",)),
    (("poly_eval", "vieta_sum", "symbolic_algebra", "quad_disc", "coeff_match"), ("symbolic_algebra",)),
    (("mod_pow", "gcd_euclid", "number_theory_olympiad", "totient_phi", "crt_rem"), ("number_theory_olympiad",)),
    (("euler_step", "ode_slope", "differential_equations", "rk2_mid", "damping_zeta"), ("differential_equations",)),
    (("grad_step", "hessian_pos", "convex_analysis", "prox_step", "dual_gap"), ("convex_analysis",)),
    (("prior_odds", "bayes_post", "bayesian_inference", "elbo_bound", "mcmc_acc"), ("bayesian_inference",)),
    (("markov_p", "poisson_rate", "stochastic_processes", "ito_drift", "martingale_e"), ("stochastic_processes",)),
    (("itertools_n", "functools_lru", "python_stdlib_mastery", "heapq_topk", "bisect_idx"), ("python_stdlib_mastery",)),
    (("asyncio_gather", "sem_limit", "python_async_concurrency", "backpressure", "fut_done"), ("python_async_concurrency",)),
    (("typevar_t", "param_spec", "python_typing_generics", "typed_dict", "callable_sig"), ("python_typing_generics",)),
    (("move_sem", "borrow_ref", "rust_ownership_borrow", "lifetime_a", "arc_sync"), ("rust_ownership_borrow",)),
    (("seq_scan", "idx_seek", "query_plan_opt", "hash_join", "pred_push"), ("query_plan_opt",)),
    (("quorum_n", "raft_term", "raft_paxos_quorum", "fencing_tok", "paxos_prep"), ("raft_paxos_quorum",)),
)


def route_query_to_bins(query_text: str, available_shards: Sequence[str]) -> List[str]:
    """Select matching `shard_id` bins for `query_text` from `available_shards` (#607)."""
    q_low = str(query_text).lower()
    q_toks = set(_tokenize(q_low))
    shard_tokens: List[str] = []
    for kw_group, shard_substrings in _DOMAIN_BIN_KEYWORDS:
        if any((kw in q_toks or kw in q_low) for kw in kw_group):
            shard_tokens.extend(shard_substrings)
    if not shard_tokens:
        return []
    matched = [
        s for s in available_shards if any(sub in str(s).lower() for sub in shard_tokens)
    ]
    return sorted(dict.fromkeys(matched))


def _extract_confidence(body: str) -> Optional[float]:
    """Extract Provenance confidence float from a verified-memory record body, if present."""
    marker = "Provenance:"
    idx = str(body or "").rfind(marker)
    if idx >= 0:
        try:
            data = json.loads(str(body)[idx + len(marker) :].strip())
            if isinstance(data, dict) and "confidence" in data:
                return float(data["confidence"])
        except Exception:
            pass
    return None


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


def pack_context_shards(
    hits: Sequence[Dict[str, Any]],
    tokenizer: Any,
    *,
    max_prompt_tokens: int,
    query_text: str = "",
) -> tuple[str, List[str]]:
    """Priority-pack deduplicated SME hits within `max_prompt_tokens` (#622).

    Ranks hits by `(confidence, -score_or_rank)`, drops near-duplicate bodies, and
    packs as many entries as fit inside `max_prompt_tokens` alongside `query_text`.
    Returns `(formatted_context_with_trailing_newline, packed_lines)`.
    """
    if not hits:
        return "", []

    def _priority(item: tuple[int, Dict[str, Any]]) -> tuple[float, float, int]:
        idx, h = item
        conf = _extract_confidence(str(h.get("body", "")))
        eff_conf = conf if conf is not None else 1.0
        score = float(h.get("score", 0.0) or 0.0)
        return (-eff_conf, -score, idx)

    ordered = [h for _, h in sorted(enumerate(hits), key=_priority)]
    seen_bodies: set[str] = set()
    ctx_lines: List[str] = []
    budget = max(1, int(max_prompt_tokens))

    for h in ordered:
        body = " ".join(str(h.get("body", "")).split())
        if not body:
            continue
        dedup_key = body[:100].lower()
        if dedup_key in seen_bodies:
            continue
        seen_bodies.add(dedup_key)
        cand_line = f"- ({h['shard_id']}): {body[:160]}"
        cand_ctx = "[SME_SHARD_CONTEXT]\n" + "\n".join(ctx_lines + [cand_line]) + "\n[/SME_SHARD_CONTEXT]\n"
        if len(tokenizer.encode(f"{cand_ctx}{query_text}")) <= budget:
            ctx_lines.append(cand_line)
        elif not ctx_lines:
            # Fit a shorter excerpt if even the first hit exceeds budget
            short_line = f"- ({h['shard_id']}): {body[:48]}"
            short_ctx = f"[SME_SHARD_CONTEXT]\n{short_line}\n[/SME_SHARD_CONTEXT]\n"
            if len(tokenizer.encode(f"{short_ctx}{query_text}")) <= budget:
                ctx_lines.append(short_line)
            break
        else:
            break

    if not ctx_lines:
        return "", []
    ctx = "[SME_SHARD_CONTEXT]\n" + "\n".join(ctx_lines) + "\n[/SME_SHARD_CONTEXT]\n"
    return ctx, ctx_lines


def compress_prompt_history(
    turns: Sequence[str],
    tokenizer: Any,
    *,
    max_tokens: int,
    keep_recent: int = 2,
) -> List[str]:
    """Keep the most recent `keep_recent` turns and compact older turns to fit `max_tokens` (#649)."""
    if not turns:
        return []
    budget = max(1, int(max_tokens))
    turns_l = [str(t) for t in turns]
    recent_n = max(1, min(len(turns_l), int(keep_recent)))
    recent = turns_l[-recent_n:]
    older = turns_l[:-recent_n]

    selected: List[str] = list(recent)
    while len(selected) > 1 and len(tokenizer.encode("\n".join(selected))) > budget:
        selected.pop(0)

    if len(tokenizer.encode("\n".join(selected))) > budget:
        # Truncate the single remaining turn cleanly to fit budget
        words = selected[0].split()
        while len(words) > 1 and len(tokenizer.encode(" ".join(words))) > budget:
            words.pop(0)
        return [" ".join(words)]

    prefix: List[str] = []
    for old in reversed(older):
        compact = " ".join(old.split())[:100]
        cand = [compact] + prefix + selected
        if len(tokenizer.encode("\n".join(cand))) <= budget:
            prefix.insert(0, compact)
        else:
            break
    return prefix + selected


def _default_http_fetch(url: str, *, timeout_sec: float = 15.0) -> bytes:
    headers = {"User-Agent": "AIXZero-RemoteSMERetriever/1.0"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
        return resp.read()


class RemoteGitHubSMERetriever:
    """On-demand online SME shard retriever backed by a GitHub repo + bounded LRU cache (#519)."""

    def __init__(
        self,
        repo: str = "pfolex/aix-sme-shards",
        *,
        branch: str = "main",
        cache_dir: Optional[Path] = None,
        max_cache_mb: float = 100.0,
        fetcher: Optional[Callable[[str], bytes]] = None,
    ) -> None:
        self.repo = str(repo)
        self.branch = str(branch)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache/aix_sme_shards")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_cache_bytes = max(1024, int(float(max_cache_mb) * 1024 * 1024))
        self._fetcher = fetcher if fetcher is not None else _default_http_fetch
        self._manifest: Optional[Dict[str, Any]] = None

    def manifest_url(self) -> str:
        return f"https://raw.githubusercontent.com/{self.repo}/{self.branch}/manifest.json"

    def sync_manifest(self) -> Dict[str, Any]:
        """Fetch manifest and diff shard SHA-256s against local cache to skip unchanged shards (#549)."""
        manifest_cache = self.cache_dir / "manifest.json"
        old_shas: Dict[str, str] = {}
        if manifest_cache.is_file():
            try:
                old_m = json.loads(manifest_cache.read_text(encoding="utf-8"))
                old_shas = {
                    str(s["shard_id"]): str(s.get("sha256", ""))
                    for s in old_m.get("shards", [])
                    if "shard_id" in s
                }
            except Exception:
                pass

        raw = self._fetcher(self.manifest_url())
        new_m = json.loads(raw.decode("utf-8"))
        self._manifest = new_m
        manifest_cache.write_bytes(raw)

        changed: List[str] = []
        unchanged: List[str] = []
        for s in new_m.get("shards", []):
            sid = str(s.get("shard_id", ""))
            new_sha = str(s.get("sha256", ""))
            cached = self.cache_dir / f"{sid}.jsonl"
            if sid and new_sha and old_shas.get(sid) == new_sha and cached.is_file():
                unchanged.append(sid)
            elif sid:
                changed.append(sid)
        return {
            "not_modified": len(changed) == 0 and len(unchanged) > 0,
            "changed_shards": changed,
            "unchanged_shards": unchanged,
        }

    def fetch_manifest(self, *, refresh: bool = False) -> Dict[str, Any]:
        if self._manifest is None or refresh:
            raw = self._fetcher(self.manifest_url())
            self._manifest = json.loads(raw.decode("utf-8"))
        return self._manifest

    def route_shards(
        self,
        query_text: str,
        *,
        max_shards: int = 2,
        shard_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        manifest = self.fetch_manifest()
        shards = list(manifest.get("shards", []))
        if shard_filter:
            shards = [s for s in shards if str(s.get("shard_id")) == str(shard_filter)]
        q_toks = set(_tokenize(query_text))
        scored: List[tuple[int, Dict[str, Any]]] = []
        for s in shards:
            meta_txt = " ".join(
                [str(s.get("shard_id", "")), str(s.get("description", ""))]
                + [str(k) for k in s.get("keywords", [])]
            )
            overlap = sum(1 for t in set(_tokenize(meta_txt)) if t in q_toks)
            scored.append((overlap, s))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        chosen = [s for ov, s in scored if ov > 0][: int(max_shards)]
        return chosen if chosen else [s for _, s in scored[: int(max_shards)]]

    def _evict_lru_if_needed(self, *, keep_path: Optional[Path] = None) -> None:
        files = [p for p in self.cache_dir.iterdir() if p.is_file() and p.suffix == ".jsonl"]
        total = sum(p.stat().st_size for p in files)
        if total <= self.max_cache_bytes:
            return
        files.sort(key=lambda p: p.stat().st_atime)
        for p in files:
            if total <= self.max_cache_bytes:
                break
            if keep_path is not None and p.resolve() == keep_path.resolve():
                continue
            sz = p.stat().st_size
            p.unlink(missing_ok=True)
            total -= sz

    def _fetch_and_cache_shard(self, shard_meta: Dict[str, Any]) -> Path:
        shard_id = str(shard_meta["shard_id"])
        cached = self.cache_dir / f"{shard_id}.jsonl"
        expected_sha = shard_meta.get("sha256")
        if cached.is_file():
            if not expected_sha or hashlib.sha256(cached.read_bytes()).hexdigest() == expected_sha:
                os.utime(cached, None)
                return cached
        url = shard_meta.get("url") or f"https://raw.githubusercontent.com/{self.repo}/{self.branch}/{shard_meta['path']}"
        data = self._fetcher(str(url))
        if expected_sha:
            got_sha = hashlib.sha256(data).hexdigest()
            if got_sha != expected_sha:
                raise ValueError(f"SHA256 mismatch for shard {shard_id}: expected {expected_sha}, got {got_sha}")
        cached.write_bytes(data)
        self._evict_lru_if_needed(keep_path=cached)
        return cached

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 3,
        max_shards: int = 2,
        shard_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        tokens = _tokenize(query_text)
        if not tokens or int(top_k) <= 0:
            return []
        q_set = set(tokens)
        routed = self.route_shards(query_text, max_shards=int(max_shards), shard_filter=shard_filter)
        scored: List[Dict[str, Any]] = []
        for shard_meta in routed:
            shard_id = str(shard_meta["shard_id"])
            local_file = self._fetch_and_cache_shard(shard_meta)
            for idx, line in enumerate(local_file.read_text(encoding="utf-8", errors="ignore").splitlines()):
                if not line.strip():
                    continue
                row = json.loads(line)
                title = str(row.get("title") or row.get("prompt") or shard_id)[:120]
                if "body" in row:
                    body = str(row["body"])
                elif "prompt" in row and ("completion" in row or "target" in row):
                    body = f"{row['prompt']}\nAnswer: {row.get('completion', row.get('target', ''))}"
                else:
                    body = str(row.get("text", ""))
                doc_toks = _tokenize(f"{title} {body}")
                overlap = sum(1 for t in doc_toks if t in q_set)
                if overlap == 0:
                    continue
                score = overlap / math.sqrt(max(1, len(doc_toks)))
                scored.append(
                    {
                        "shard_id": shard_id,
                        "record_id": str(row.get("record_id", f"{shard_id}:{idx}")),
                        "title": title,
                        "body": body,
                        "source": f"github:{self.repo}/{shard_meta.get('path', shard_id)}",
                        "score": round(score, 4),
                    }
                )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[: int(top_k)]


def export_sme_shards_bundle(repo_root: Path, output_dir: Path) -> Dict[str, Any]:
    """Export local SME shards into a GitHub-ready `manifest.json` + `shards/*.jsonl` bundle (#519)."""
    out = Path(output_dir)
    shards_dir = out / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    tmp_db = out / ".tmp_export.sqlite3"
    ret = SMEShardRetriever(tmp_db)
    ret.index_workspace(Path(repo_root))

    with ret._connect() as conn:
        rows = conn.execute("SELECT shard_id, record_id, title, body, source FROM sme_records").fetchall()
    tmp_db.unlink(missing_ok=True)

    grouped: Dict[str, List[Dict[str, str]]] = {}
    for shard_id, record_id, title, body, source in rows:
        grouped.setdefault(str(shard_id), []).append(
            {"record_id": str(record_id), "title": str(title), "body": str(body), "source": str(source)}
        )

    manifest_shards: List[Dict[str, Any]] = []
    for shard_id, items in sorted(grouped.items()):
        rel_path = f"shards/{shard_id}.jsonl"
        f_path = out / rel_path
        payload = ("\n".join(json.dumps(it) for it in items) + "\n").encode("utf-8")
        f_path.write_bytes(payload)
        kw = sorted({t for it in items[:10] for t in _tokenize(f"{shard_id} {it['title']}") if len(t) > 2})[:12]
        manifest_shards.append(
            {
                "shard_id": shard_id,
                "path": rel_path,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
                "record_count": len(items),
                "keywords": kw,
            }
        )

    manifest = {"schema_version": "1.0.0", "shards": manifest_shards}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": str(out), "shard_count": len(manifest_shards), "total_records": len(rows)}


def _embed_text_dense(text: str, dim: int = 256) -> List[float]:
    """Zero-dependency L2-normalized dense hashed char-3gram + token bi-encoder vector."""
    import math

    vec = [0.0] * int(dim)
    s = " ".join(str(text).lower().split())[:512]
    for tok in _tokenize(s):
        idx = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16) % int(dim)
        vec[idx] += 1.5
    for i in range(max(0, len(s) - 2)):
        tri = s[i : i + 3]
        idx = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).hexdigest(), 16) % int(dim)
        vec[idx] += 0.5
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-9:
        vec = [v / norm for v in vec]
    return vec


def contextualize_sme_record(shard_id: str, title: str, body: str) -> str:
    """Contextual Retrieval prefixing so isolated SME cards retain domain/topic disambiguation."""
    ctx = f"[Domain: {shard_id} | Topic: {str(title).strip()[:80]}]"
    b = str(body).strip()
    return b if b.startswith("[Domain:") else f"{ctx} {b}"


def colbert_maxsim_score(query: str, doc_text: str, *, dim: int = 96) -> float:
    """ColBERT-style token-level late-interaction MaxSim score over normalized token vectors."""
    q_toks = _tokenize(query)[:24]
    d_toks = _tokenize(doc_text)[:64]
    if not q_toks or not d_toks:
        return 0.0
    d_vecs = [_embed_text_dense(dt, dim=dim) for dt in d_toks]
    total = 0.0
    for qt in q_toks:
        qv = _embed_text_dense(qt, dim=dim)
        best_sim = max(sum(a * b for a, b in zip(qv, dv)) for dv in d_vecs)
        total += max(0.0, best_sim)
    return total / float(len(q_toks))


def ollama_embed_text(text: str, *, model: str = "deepseek-r1:1.5b", timeout_sec: int = 10) -> Optional[List[float]]:
    """Fetch an L2-normalized dense embedding from local Ollama /api/embeddings when available."""
    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/embeddings",
            data=json.dumps({"model": str(model), "prompt": str(text)[:512]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=int(timeout_sec)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        emb = data.get("embedding")
        if isinstance(emb, list) and emb:
            vec = [float(v) for v in emb]
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 1e-9:
                return [v / norm for v in vec]
    except Exception:
        return None
    return None


def hybrid_rerank_hits(
    query: str,
    hits: Sequence[Dict[str, Any]],
    *,
    alpha: float = 0.5,
    min_hybrid_score: float = 0.10,
    query_dense_vec: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """Combine FTS5/lexical rank, dense bi-encoder/hash cosine, and ColBERT MaxSim late interaction."""
    if not hits:
        return []
    q_vec = list(query_dense_vec) if query_dense_vec is not None else _embed_text_dense(query)
    scored: List[tuple[float, Dict[str, Any]]] = []
    for rank_i, h in enumerate(hits):
        lex = 1.0 / float(rank_i + 1)
        doc_txt = contextualize_sme_record(
            str(h.get("shard_id", "general")),
            str(h.get("title", "")),
            str(h.get("body", ""))[:300],
        )
        h_vec = h.get("dense_vec")
        if isinstance(h_vec, (list, tuple)) and len(h_vec) == len(q_vec):
            d_vec = [float(v) for v in h_vec]
        else:
            d_vec = _embed_text_dense(doc_txt, dim=len(q_vec))
        cos = sum(a * b for a, b in zip(q_vec, d_vec))
        maxsim = colbert_maxsim_score(query, doc_txt)
        sem = 0.5 * max(0.0, cos) + 0.5 * maxsim
        hyb = (1.0 - float(alpha)) * lex + float(alpha) * sem
        if hyb >= float(min_hybrid_score):
            item = dict(h)
            item["hybrid_score"] = round(hyb, 4)
            scored.append((hyb, item))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [it for _, it in scored]
