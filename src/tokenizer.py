"""Byte-level BPE tokenizer for Bengali text, implemented from scratch.

Design (following the proposal):
- The base vocabulary is all 256 byte values, so no character is ever
  out of vocabulary -- conjuncts (যুক্তাক্ষর), vowel signs (কার), emoji and
  even broken text all round-trip losslessly through UTF-8 bytes.
- Three special tokens sit below the bytes: <pad>=0, <bos>=1, <eos>=2.
- Training repeatedly merges the most frequent adjacent pair inside
  whitespace-delimited chunks (merges never cross a space, which keeps
  word boundaries meaningful), until the target vocabulary is reached.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SPECIALS = ["<pad>", "<bos>", "<eos>"]
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
BYTE_OFFSET = len(SPECIALS)          # byte b -> id b + 3
BASE_VOCAB = BYTE_OFFSET + 256       # 259
_CHUNK = re.compile(r"\s+|\S+")


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges: list[tuple[int, int]] = list(merges or [])
        self._rebuild()

    def _rebuild(self) -> None:
        self.token_bytes: dict[int, bytes] = {i: b"" for i in range(len(SPECIALS))}
        for b in range(256):
            self.token_bytes[b + BYTE_OFFSET] = bytes([b])
        self.ranks: dict[tuple[int, int], int] = {}
        for rank, (a, b) in enumerate(self.merges):
            new_id = BASE_VOCAB + rank
            self.token_bytes[new_id] = self.token_bytes[a] + self.token_bytes[b]
            self.ranks[(a, b)] = rank
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return BASE_VOCAB + len(self.merges)

    # ------------------------------------------------------------------ train
    @classmethod
    def train(cls, texts, vocab_size: int, verbose: bool = False) -> "BPETokenizer":
        """Learn merges from an iterable of strings (or one big string)."""
        if isinstance(texts, str):
            texts = [texts]
        if vocab_size < BASE_VOCAB:
            raise ValueError(f"vocab_size must be >= {BASE_VOCAB}")
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(_CHUNK.findall(text))
        # Each unique chunk is a list of token ids, weighted by frequency.
        chunks: dict[str, list[int]] = {
            c: [b + BYTE_OFFSET for b in c.encode("utf-8")] for c in counts
        }
        merges: list[tuple[int, int]] = []
        for step in range(vocab_size - BASE_VOCAB):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for chunk, ids in chunks.items():
                w = counts[chunk]
                for pair in zip(ids, ids[1:]):
                    pair_counts[pair] += w
            if not pair_counts:
                break
            # Most frequent pair; deterministic tie-break on the pair itself.
            best = min(pair_counts, key=lambda p: (-pair_counts[p], p))
            if pair_counts[best] < 2:
                break
            new_id = BASE_VOCAB + len(merges)
            merges.append(best)
            for chunk, ids in chunks.items():
                if len(ids) < 2:
                    continue
                merged, i = [], 0
                while i < len(ids):
                    if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(ids[i])
                        i += 1
                chunks[chunk] = merged
            if verbose and (step + 1) % 500 == 0:
                print(f"  merge {step + 1}/{vocab_size - BASE_VOCAB}: {best} -> {new_id}")
        return cls(merges)

    # ----------------------------------------------------------------- encode
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return list(cached)
        ids = [b + BYTE_OFFSET for b in chunk.encode("utf-8")]
        while len(ids) >= 2:
            # Merge the lowest-rank (earliest learned) pair present.
            best_rank, best_pair = None, None
            for pair in zip(ids, ids[1:]):
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            new_id = BASE_VOCAB + best_rank
            merged, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best_pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        if len(self._cache) < 200_000:
            self._cache[chunk] = list(ids)
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [BOS_ID] if add_bos else []
        for chunk in _CHUNK.findall(text):
            ids.extend(self._encode_chunk(chunk))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids, skip_special: bool = True) -> str:
        raw = bytearray()
        for i in ids:
            i = int(i)
            if i < len(SPECIALS):
                if not skip_special:
                    raw.extend(SPECIALS[i].encode("utf-8"))
                continue
            raw.extend(self.token_bytes.get(i, b""))
        return raw.decode("utf-8", errors="replace")

    # --------------------------------------------------------------------- io
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "format": "bornoboonon-byte-bpe-v1",
            "specials": SPECIALS,
            "vocab_size": self.vocab_size,
            "merges": [list(m) for m in self.merges],
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(m) for m in data["merges"]])

    def describe_token(self, token_id: int) -> str:
        if token_id < len(SPECIALS):
            return SPECIALS[token_id]
        return self.token_bytes[token_id].decode("utf-8", errors="replace")
