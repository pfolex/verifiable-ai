"""Deterministic subword BPE tokenizer track for 36.6M+ AIXZero English/reasoning models (#488).

Never alters `aix_zero/tokenizer.py` (`build_v11_tokenizer`, 134 tokens) so `v11` checkpoints
remain 100% untouched and strictly verifiable.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

_SPECIAL_SPLIT_RE = re.compile(r"(<think>|</think>|<ans>|</ans>|<pad>|<bos>|<eos>)")
_WS_CHUNK_RE = re.compile(r"\S+|\s+")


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
        self._has_ws_merges: bool = any(
            any(ch.isspace() for ch in a) or any(ch.isspace() for ch in b) for a, b in self.merges
        )
        self._piece_cache: Dict[str, List[int]] = {}

        self.pad_id: int = self.token_to_id["<pad>"]
        self.bos_id: int = self.token_to_id["<bos>"]
        self.eos_id: int = self.token_to_id["<eos>"]
        self.end_ans_id: int = self.token_to_id["</ans>"]
        self.unk_id: int = self.token_to_id["<unk>"]
        self.vocab_size: int = len(self.id_to_token)
        self.vocab_sha256: str = hashlib.sha256(
            json.dumps({"vocab": self.id_to_token, "merges": self.merges}, ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        self._rust_tok = self._build_rust_tokenizer()

    def _build_rust_tokenizer(self):
        try:
            from tokenizers import Regex, Tokenizer
            from tokenizers.models import BPE
            from tokenizers.pre_tokenizers import Split

            rt = Tokenizer(BPE(vocab=self.token_to_id, merges=self.merges, unk_token="<unk>"))
            if not self._has_ws_merges:
                rt.pre_tokenizer = Split(Regex(r"\S+|\s+"), behavior="isolated")
            rt.add_special_tokens([t for t in SPECIAL_TOKENS if t != "<unk>"])
            return rt
        except Exception:
            return None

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
        from collections import defaultdict

        iter_counts = counts.most_common(15000) if len(counts) > 15000 else counts.items()
        for w, freq in iter_counts:
            if char_identifiers and any(c.islower() for c in w):
                # Keep lowercase identifiers & words character-atomic so unseen keys never collide with merges (#591)
                continue
            if len(w) <= 64:
                word_seqs.append((list(w), freq))

        digit_toks = {chr(c) for c in range(48, 58)}
        pair_counts: Counter[Tuple[str, str]] = Counter()
        pair_to_words: Dict[Tuple[str, str], set] = defaultdict(set)
        for idx, (seq, freq) in enumerate(word_seqs):
            for i in range(len(seq) - 1):
                pa, pb = seq[i], seq[i + 1]
                if split_digits and (pa in digit_toks or pb in digit_toks):
                    continue
                pair = (pa, pb)
                pair_counts[pair] += freq
                pair_to_words[pair].add(idx)

        merges: List[Tuple[str, str]] = []
        while len(vocab) < int(target_vocab_size) and pair_counts:
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            merged_tok = best_pair[0] + best_pair[1]
            if merged_tok not in seen:
                vocab.append(merged_tok)
                seen.add(merged_tok)
            merges.append(best_pair)
            a, b = best_pair
            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)
            for idx in affected:
                seq, freq = word_seqs[idx]
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pa, pb = seq[i], seq[i + 1]
                    if split_digits and (pa in digit_toks or pb in digit_toks):
                        continue
                    old_p = (pa, pb)
                    if old_p in pair_counts:
                        pair_counts[old_p] -= freq
                        if pair_counts[old_p] <= 0:
                            pair_counts.pop(old_p, None)
                    pair_to_words[old_p].discard(idx)
                out: List[str] = []
                i = 0
                while i < len(seq):
                    if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                        out.append(merged_tok)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                word_seqs[idx] = (out, freq)
                for i in range(len(out) - 1):
                    pa, pb = out[i], out[i + 1]
                    if split_digits and (pa in digit_toks or pb in digit_toks):
                        continue
                    new_p = (pa, pb)
                    pair_counts[new_p] += freq
                    pair_to_words[new_p].add(idx)

        return cls(vocab, merges)

    def _encode_bpe_piece(self, piece: str) -> List[int]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached
        symbols = list(piece)
        n = len(symbols)
        rank_get = self._merge_rank.get
        if n <= 24:
            sentinel = len(self.merges) + 1
            while len(symbols) > 1:
                best_idx = -1
                best_rank = sentinel
                for i in range(len(symbols) - 1):
                    rank = rank_get((symbols[i], symbols[i + 1]))
                    if rank is not None and rank < best_rank:
                        best_rank = rank
                        best_idx = i
                if best_idx < 0:
                    break
                symbols[best_idx : best_idx + 2] = [symbols[best_idx] + symbols[best_idx + 1]]
        else:
            import heapq

            prev_i = [i - 1 for i in range(n)]
            next_i = [i + 1 if i + 1 < n else -1 for i in range(n)]
            alive = [True] * n
            heap: List[Tuple[int, int]] = []
            for i in range(n - 1):
                r = rank_get((symbols[i], symbols[i + 1]))
                if r is not None:
                    heapq.heappush(heap, (r, i))
            while heap:
                r, i = heapq.heappop(heap)
                if not alive[i]:
                    continue
                j = next_i[i]
                if j < 0 or not alive[j]:
                    continue
                if rank_get((symbols[i], symbols[j])) != r:
                    continue
                symbols[i] = symbols[i] + symbols[j]
                alive[j] = False
                nj = next_i[j]
                next_i[i] = nj
                if nj >= 0:
                    prev_i[nj] = i
                pi = prev_i[i]
                if pi >= 0:
                    rp = rank_get((symbols[pi], symbols[i]))
                    if rp is not None:
                        heapq.heappush(heap, (rp, pi))
                if nj >= 0:
                    rn = rank_get((symbols[i], symbols[nj]))
                    if rn is not None:
                        heapq.heappush(heap, (rn, i))
            symbols = [symbols[k] for k in range(n) if alive[k]]

        tok_get = self.token_to_id.get
        unk = self.unk_id
        out = [tok_get(s, unk) for s in symbols]
        if len(self._piece_cache) < 131072:
            self._piece_cache[piece] = out
        return out

    def _encode_plain(self, segment: str) -> List[int]:
        if not segment:
            return []
        if self._has_ws_merges:
            return self._encode_bpe_piece(segment)
        ids: List[int] = []
        for piece in _WS_CHUNK_RE.findall(segment):
            ids.extend(self._encode_bpe_piece(piece))
        return ids

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids: List[int] = [self.bos_id] if add_bos else []
        s = str(text)
        if s:
            if self._rust_tok is not None:
                ids.extend(self._rust_tok.encode(s, add_special_tokens=True).ids)
            else:
                for part in _SPECIAL_SPLIT_RE.split(s):
                    if not part:
                        continue
                    sp_id = self.token_to_id.get(part) if part.startswith("<") and part.endswith(">") else None
                    if sp_id is not None and part in ("<think>", "</think>", "<ans>", "</ans>", "<pad>", "<bos>", "<eos>"):
                        ids.append(sp_id)
                    else:
                        ids.extend(self._encode_plain(part))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(
        self, texts: Sequence[str], *, add_bos: bool = True, add_eos: bool = False
    ) -> List[List[int]]:
        """Batch-encode texts using Rust `tokenizers` when available."""
        if self._rust_tok is not None and texts:
            str_texts = [str(t) for t in texts]
            encs = self._rust_tok.encode_batch(str_texts, add_special_tokens=True)
            out: List[List[int]] = []
            for s, enc in zip(str_texts, encs):
                row: List[int] = [self.bos_id] if add_bos else []
                if s:
                    row.extend(enc.ids)
                if add_eos:
                    row.append(self.eos_id)
                out.append(row)
            return out
        return [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]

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

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = True,
        add_eos: bool = False,
    ) -> List[List[int]]:
        """Encode a batch of texts using the cached regex + BPE piece table (#714)."""
        enc = self.encode
        return [enc(t, add_bos=add_bos, add_eos=add_eos) for t in texts]

    def decode_batch(self, id_lists: Sequence[Sequence[int]], *, skip_special: bool = False) -> List[str]:
        """Decode a batch of token ID sequences (#714)."""
        dec = self.decode
        return [dec(ids, skip_special=skip_special) for ids in id_lists]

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
