"""Deterministic subword BPE tokenizer track for 36.6M+ AIXZero English/reasoning models (#488).

Never alters `aix_zero/tokenizer.py` (`build_v11_tokenizer`, 134 tokens) so `v11` checkpoints
remain 100% untouched and strictly verifiable.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


SPECIAL_TOKENS: Tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<think>",
    "</think>",
    "<ans>",
    "</ans>",
    "<unk>",
)


class AIXSubwordTokenizer:
    """Deterministic byte/char-seeded BPE subword tokenizer compatible with `AIXZeroModel`."""

    def __init__(self, vocab: Sequence[str], merges: Sequence[Tuple[str, str]]) -> None:
        self.id_to_token: List[str] = list(vocab)
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.id_to_token)}
        self.merges: List[Tuple[str, str]] = [tuple(m) for m in merges]
        self._merge_rank: Dict[Tuple[str, str], int] = {m: i for i, m in enumerate(self.merges)}

        self.pad_id: int = self.token_to_id["<pad>"]
        self.bos_id: int = self.token_to_id["<bos>"]
        self.eos_id: int = self.token_to_id["<eos>"]
        self.end_ans_id: int = self.token_to_id["</ans>"]
        self.unk_id: int = self.token_to_id["<unk>"]
        self.vocab_size: int = len(self.id_to_token)
        self.vocab_sha256: str = hashlib.sha256(
            json.dumps({"vocab": self.id_to_token, "merges": self.merges}, ensure_ascii=True).encode("utf-8")
        ).hexdigest()

    def prefix_sha256(self, prefix_len: int) -> str:
        sub = self.id_to_token[: int(prefix_len)]
        return hashlib.sha256(json.dumps(sub, ensure_ascii=True).encode("utf-8")).hexdigest()

    @classmethod
    def train_from_texts(
        cls,
        texts: Sequence[str],
        *,
        target_vocab_size: int = 1024,
        split_digits: bool = True,
        char_identifiers: bool = False,
    ) -> "AIXSubwordTokenizer":
        import re as _re

        _STRUCTURAL_LOWER = frozenset({
            "if", "then", "else", "and", "or", "def", "return", "for", "in",
            "total", "limit", "mul", "inc", "conflict", "compose", "of", "to",
            "not_in_context", "apply", "value", "status", "decision", "follow",
        })
        vocab: List[str] = list(SPECIAL_TOKENS)
        seen = set(vocab)
        # Seed with printable ASCII + observed characters so any English/code text encodes losslessly
        for code in range(32, 127):
            ch = chr(code)
            if ch not in seen:
                vocab.append(ch)
                seen.add(ch)
        for ch in ("\n", "\t"):
            if ch not in seen:
                vocab.append(ch)
                seen.add(ch)
        for txt in texts:
            for ch in str(txt):
                if ch not in seen:
                    vocab.append(ch)
                    seen.add(ch)

        # Build word-piece frequency table (splitting on whitespace, preserving spaces as leading chars)
        word_seqs: List[Tuple[List[str], int]] = []
        counts: Counter[str] = Counter()
        for txt in texts:
            for tok in str(txt).split(" "):
                if tok:
                    counts[tok] += 1
                    counts[" " + tok] += 1
        for w, freq in counts.items():
            if char_identifiers:
                # Keep non-keyword lowercase identifier segments character-atomic (#591)
                parts = _re.split(r"([A-Za-z_]+)", w)
                is_ident_word = any(
                    p.isalpha() and p.islower() and len(p) >= 3 and p not in _STRUCTURAL_LOWER
                    for p in parts
                )
                if is_ident_word:
                    continue
            word_seqs.append((list(w), freq))

        merges: List[Tuple[str, str]] = []
        while len(vocab) < int(target_vocab_size):
            pair_counts: Counter[Tuple[str, str]] = Counter()
            for seq, freq in word_seqs:
                for i in range(len(seq) - 1):
                    if split_digits and (any(c.isdigit() for c in seq[i]) or any(c.isdigit() for c in seq[i + 1])):
                        continue
                    pair_counts[(seq[i], seq[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            merged_tok = best_pair[0] + best_pair[1]
            if merged_tok in seen:
                # Remove exhausted pair by merging anyway without duplicating vocab
                pass
            else:
                vocab.append(merged_tok)
                seen.add(merged_tok)
            merges.append(best_pair)
            new_seqs: List[Tuple[List[str], int]] = []
            a, b = best_pair
            for seq, freq in word_seqs:
                out: List[str] = []
                i = 0
                while i < len(seq):
                    if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                        out.append(merged_tok)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                new_seqs.append((out, freq))
            word_seqs = new_seqs

        return cls(vocab, merges)

    def _encode_plain(self, segment: str) -> List[int]:
        if not segment:
            return []
        symbols = list(segment)
        while len(symbols) > 1:
            best_idx = -1
            best_rank = len(self.merges) + 1
            for i in range(len(symbols) - 1):
                rank = self._merge_rank.get((symbols[i], symbols[i + 1]))
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_idx = i
            if best_idx < 0:
                break
            a, b = symbols[best_idx], symbols[best_idx + 1]
            symbols = symbols[:best_idx] + [a + b] + symbols[best_idx + 2 :]
        return [self.token_to_id.get(s, self.unk_id) for s in symbols]

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids: List[int] = [self.bos_id] if add_bos else []
        s = str(text)
        specials = ("<think>", "</think>", "<ans>", "</ans>", "<pad>", "<bos>", "<eos>")
        i = 0
        buf: List[str] = []
        while i < len(s):
            matched = next((sp for sp in specials if s.startswith(sp, i)), None)
            if matched is not None:
                if buf:
                    ids.extend(self._encode_plain("".join(buf)))
                    buf.clear()
                ids.append(self.token_to_id[matched])
                i += len(matched)
            else:
                buf.append(s[i])
                i += 1
        if buf:
            ids.extend(self._encode_plain("".join(buf)))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special: bool = False) -> str:
        special_set = set(SPECIAL_TOKENS)
        parts: List[str] = []
        for idx in ids:
            tid = int(idx)
            tok = self.id_to_token[tid] if 0 <= tid < self.vocab_size else "<unk>"
            if skip_special and tok in special_set:
                continue
            parts.append(tok)
        return "".join(parts)

    def save(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps({"vocab": self.id_to_token, "merges": self.merges}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "AIXSubwordTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["vocab"], [tuple(m) for m in data["merges"]])


def build_default_bpe_tokenizer(
    *,
    repo_root: Optional[Path] = None,
    target_vocab_size: int = 1024,
) -> AIXSubwordTokenizer:
    """Train a deterministic BPE tokenizer over AIX curriculum + subject_packs + GSM8K sample."""
    from aix_zero.meta_ai_autopilot import build_meta_ai_self_improvement_curriculum

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    texts: List[str] = []
    for it in build_meta_ai_self_improvement_curriculum(cycle_index=1):
        texts.append(it["prompt"])
        texts.append(it["completion"])
    gsm = root / "aix_zero/benchmarks/gsm8k_pinned_sample.jsonl"
    if gsm.is_file():
        for line in gsm.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                texts.append(str(row.get("prompt", "")))
                texts.append(str(row.get("answer", "")))
    packs_dir = root / "subject_packs"
    if packs_dir.is_dir():
        for p in sorted(packs_dir.glob("*/train.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    texts.append(str(row.get("prompt", "")))
                    texts.append(str(row.get("target", "")))
    return AIXSubwordTokenizer.train_from_texts(texts, target_vocab_size=target_vocab_size)
