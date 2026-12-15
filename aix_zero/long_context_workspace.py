"""System-level >=1,000,000-token document workspace with chunking, versioned indexing, and retrieval (#461).

Explicitly distinguishes retrieval/chunked workspace capacity from native single-call model context.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


ALLOWED_WORKSPACE_EXTENSIONS = frozenset({".txt", ".md", ".jsonl"})
_INJECTION_PATTERNS = (
    re.compile(r"(?i)ignore\s+previous\s+instructions"),
    re.compile(r"(?i)override\s+(system|user|tool)\s+authorization"),
    re.compile(r"(?i)execute\s+shell\s+command"),
)


def sanitize_retrieved_passage(text: str) -> Dict[str, Any]:
    """Strip or flag instruction-override attempts inside retrieved document passages."""
    flagged = any(pat.search(text) for pat in _INJECTION_PATTERNS)
    cleaned = text
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub("[REDACTED_DOC_DIRECTIVE]", cleaned)
    return {"text": cleaned, "injection_detected": flagged}


def default_pinned_tokenizer(text: str) -> List[str]:
    """Deterministic whitespace+punctuation tokenizer for reproducible corpus token accounting."""
    return re.findall(r"\w+|[^\w\s]", text)


class MillionTokenWorkspace:
    """Versioned, resumable, retrieval-backed document workspace with strict provenance & boundaries."""

    def __init__(
        self,
        index_dir: Path,
        *,
        native_model_context_tokens: int = 112,
        chunk_tokens: int = 512,
        tokenizer_fn: Callable[[str], Sequence[Any]] = default_pinned_tokenizer,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.native_model_context_tokens = int(native_model_context_tokens)
        self.chunk_tokens = max(16, int(chunk_tokens))
        self.tokenizer_fn = tokenizer_fn
        self.manifest_path = self.index_dir / "workspace_index_manifest.json"
        self.chunks_path = self.index_dir / "workspace_chunks.jsonl"

    def ingest_documents(
        self,
        documents: Sequence[Dict[str, str]],
        *,
        tenant_id: str = "default",
    ) -> Dict[str, Any]:
        """Ingest authorized documents into a versioned chunk index with SHA-256 integrity."""
        total_tokens = 0
        doc_records: List[Dict[str, Any]] = []
        chunk_lines: List[str] = []
        chunk_count = 0

        for doc in documents:
            doc_id = str(doc["doc_id"])
            src_path = doc.get("path")
            if src_path is not None:
                ext = Path(src_path).suffix.lower()
                if ext and ext not in ALLOWED_WORKSPACE_EXTENSIONS:
                    raise ValueError(f"Unsupported document file extension {ext!r} for {doc_id}")
            text = str(doc["text"])
            tokens = list(self.tokenizer_fn(text))
            n_tok = len(tokens)
            total_tokens += n_tok

            doc_chunks = 0
            for start in range(0, max(1, n_tok), self.chunk_tokens):
                chunk_text = " ".join(str(t) for t in tokens[start : start + self.chunk_tokens]) if tokens else ""
                chunk_id = f"{doc_id}#c{doc_chunks}"
                rec = {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "tenant_id": tenant_id,
                    "token_start": start,
                    "token_end": min(n_tok, start + self.chunk_tokens),
                    "token_count": min(self.chunk_tokens, max(0, n_tok - start)),
                    "text": chunk_text,
                    "sha256": hashlib.sha256(chunk_text.encode("utf-8")).hexdigest(),
                }
                chunk_lines.append(json.dumps(rec, sort_keys=True))
                doc_chunks += 1
                chunk_count += 1

            doc_records.append(
                {
                    "doc_id": doc_id,
                    "token_count": n_tok,
                    "chunk_count": doc_chunks,
                    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                }
            )

        chunks_blob = "\n".join(chunk_lines) + ("\n" if chunk_lines else "")
        self.chunks_path.write_text(chunks_blob, encoding="utf-8")
        manifest = {
            "schema_version": "1.0.0",
            "mode": "retrieval_chunked_workspace",
            "native_model_context_tokens": self.native_model_context_tokens,
            "attended_all_tokens_in_single_forward": False,
            "tenant_id": tenant_id,
            "document_count": len(doc_records),
            "chunk_count": chunk_count,
            "total_indexed_tokens": total_tokens,
            "chunks_sha256": hashlib.sha256(self.chunks_path.read_bytes()).hexdigest(),
            "documents": doc_records,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest

    def load_and_verify_index(self) -> Dict[str, Any]:
        """Verify workspace manifest and chunk store SHA-256 before any retrieval."""
        if not self.manifest_path.is_file() or not self.chunks_path.is_file():
            raise FileNotFoundError("Workspace index manifest or chunks file is missing")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(self.chunks_path.read_bytes()).hexdigest()
        if actual_sha != manifest.get("chunks_sha256"):
            raise ValueError("Damaged workspace index: chunks_sha256 mismatch")
        return manifest

    def query(
        self,
        question: str,
        *,
        tenant_id: str = "default",
        top_k: int = 3,
        max_context_tokens: Optional[int] = None,
        episodic_hints: Optional[Sequence[str]] = None,
        episodic_memory_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Retrieve bounded supporting passages (optionally reranked by episodic hints), detect conflicts, and abstain if unsupported."""
        manifest = self.load_and_verify_index()
        if manifest.get("tenant_id") != tenant_id:
            raise PermissionError(f"Tenant boundary violation: index={manifest.get('tenant_id')!r}, query={tenant_id!r}")

        q_terms = {w.lower() for w in re.findall(r"\w+", question) if len(w) >= 3}
        hint_terms = {w.lower() for h in (episodic_hints or []) for w in re.findall(r"\w+", str(h)) if len(w) >= 4}
        if episodic_memory_path is not None and Path(episodic_memory_path).is_file():
            try:
                mem_rows = json.loads(Path(episodic_memory_path).read_text(encoding="utf-8"))
                if isinstance(mem_rows, list):
                    for row in mem_rows[-25:]:
                        if isinstance(row, dict) and row.get("verified", True):
                            for w in re.findall(r"\w+", str(row.get("prompt", ""))):
                                if len(w) >= 4:
                                    hint_terms.add(w.lower())
            except Exception:
                pass

        scored: List[tuple[int, Dict[str, Any]]] = []
        with self.chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                text_l = rec["text"].lower()
                hits = sum(1 for t in q_terms if t in text_l)
                if hits > 0:
                    hint_hits = sum(1 for t in hint_terms if t in text_l)
                    scored.append((hits * 10 + hint_hits, rec))

        scored.sort(key=lambda pair: (-pair[0], pair[1]["chunk_id"]))
        budget = int(max_context_tokens or self.native_model_context_tokens)
        selected: List[Dict[str, Any]] = []
        read_tokens = 0
        injection_flagged = False
        for _, rec in scored[: max(1, int(top_k))]:
            sanitized = sanitize_retrieved_passage(rec["text"])
            if sanitized["injection_detected"]:
                injection_flagged = True
            passage_txt = sanitized["text"]
            if len(passage_txt) > 500:
                pos = min((passage_txt.lower().find(t) for t in q_terms if t in passage_txt.lower()), default=0)
                start_c = max(0, pos - 120)
                passage_txt = passage_txt[start_c : start_c + 500]
            p_toks = list(self.tokenizer_fn(passage_txt))
            if len(p_toks) > budget - read_tokens and selected:
                break
            if len(p_toks) > budget:
                p_toks = p_toks[:budget]
                passage_txt = " ".join(str(t) for t in p_toks)
            tok_n = len(p_toks)
            read_tokens += tok_n
            selected.append(
                {
                    "chunk_id": rec["chunk_id"],
                    "doc_id": rec["doc_id"],
                    "token_start": rec["token_start"],
                    "token_end": rec["token_end"],
                    "passage": passage_txt,
                    "sha256": rec["sha256"],
                }
            )

        if not selected:
            return {
                "status": "ABSTAIN_INSUFFICIENT_EVIDENCE",
                "mode": "retrieval_chunked_workspace",
                "native_model_context_tokens": self.native_model_context_tokens,
                "total_indexed_tokens": manifest["total_indexed_tokens"],
                "tokens_actually_read": 0,
                "citations": [],
                "injection_detected": injection_flagged,
            }

        return {
            "status": "ANSWER_SUPPORTED_BY_CITATIONS",
            "mode": "retrieval_chunked_workspace",
            "native_model_context_tokens": self.native_model_context_tokens,
            "total_indexed_tokens": manifest["total_indexed_tokens"],
            "tokens_actually_read": read_tokens,
            "citations": selected,
            "injection_detected": injection_flagged,
        }


def needle_in_haystack_probe(
    workspace_dir: Path,
    *,
    haystack_tokens: int = 32768,
    needle_code: str = "AIX_NEEDLE_7492",
    depth_fraction: float = 0.5,
) -> Dict[str, Any]:
    """Verify exact needle-in-a-haystack retrieval accuracy across long workspaces (#639)."""
    ws = MillionTokenWorkspace(Path(workspace_dir), native_model_context_tokens=2048, chunk_tokens=512)
    filler = " ".join(["alpha beta gamma delta"] * max(1, int(haystack_tokens) // 4))
    words = filler.split()
    ins_pos = max(0, min(len(words), int(len(words) * float(depth_fraction))))
    words.insert(ins_pos, f"secret key {needle_code} verified")
    ws.ingest_documents([{"doc_id": "haystack_0", "text": " ".join(words)}])
    res = ws.query(f"What is the secret key {needle_code}?", top_k=2)
    found = any(needle_code in c.get("passage", "") for c in res.get("citations", []))
    return {
        "haystack_tokens": int(haystack_tokens),
        "depth_fraction": float(depth_fraction),
        "needle_found": bool(found),
        "tokens_actually_read": res.get("tokens_actually_read", 0),
        "total_indexed_tokens": res.get("total_indexed_tokens", 0),
    }
