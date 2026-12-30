"""Data pipeline: cleaning, Bengali filtering, de-duplication, splitting.

Pipeline (proposal section 5.1):
  raw text -> Unicode NFC normalization -> markup removal -> language
  filter -> de-duplication -> 90/5/5 train/val/test split *by document*
  (splitting by document, not by line, prevents near-duplicate leakage
  between train and test).
"""
from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from pathlib import Path

DOC_SEPARATOR = "\n\n<|doc|>\n\n"
_BENGALI = re.compile(r"[\u0980-\u09FF]")


def normalize_text(text: str) -> str:
    """NFC-normalize and tidy whitespace.

    Note: ZWJ (U+200D) / ZWNJ (U+200C) are deliberately *kept* -- they are
    meaningful in Bengali conjuncts. Only true control characters go.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        ch for ch in text
        if ch in "\n\t\u200c\u200d" or unicodedata.category(ch)[0] != "C"
    )
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_wikitext(text: str) -> str:
    """Strip MediaWiki markup, keeping the readable Bengali text."""
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    # Templates {{...}} (iterate for nesting)
    for _ in range(6):
        new = re.sub(r"\{\{[^{}]*\}\}", "", text)
        if new == text:
            break
        text = new
    text = re.sub(r"\[\[(?:File|Image|Category|চিত্র|বিষয়শ্রেণী):[^\]]*\]\]", "", text, flags=re.I)
    text = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", text)   # [[link|label]] -> label
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)            # [[link]] -> link
    text = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    text = re.sub(r"<[^>]+>", "", text)                        # remaining HTML
    text = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", text, flags=re.M)  # headings
    text = text.replace("'''", "").replace("''", "")
    text = re.sub(r"^\*+\s*", "", text, flags=re.M)
    text = re.sub(r"^\|.*$", "", text, flags=re.M)             # table rows
    return normalize_text(text)


def bengali_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if _BENGALI.match(ch)) / len(letters)


def is_mostly_bengali(text: str, threshold: float = 0.5) -> bool:
    return bengali_ratio(text) >= threshold


def dedupe_documents(documents: list[str]) -> list[str]:
    seen, out = set(), []
    for doc in documents:
        key = hashlib.sha1(re.sub(r"\s+", " ", doc).strip().encode("utf-8")).hexdigest()
        if key not in seen and doc.strip():
            seen.add(key)
            out.append(doc)
    return out


def split_documents(documents: list[str], seed: int = 42,
                    ratios: tuple[float, float, float] = (0.90, 0.05, 0.05)):
    """Deterministic document-level split. Returns (train, val, test)."""
    docs = list(documents)
    random.Random(seed).shuffle(docs)
    n = len(docs)
    if n < 3:
        return docs, docs[-1:], docs[-1:]
    n_val = max(1, round(n * ratios[1]))
    n_test = max(1, round(n * ratios[2]))
    n_train = max(1, n - n_val - n_test)
    return docs[:n_train], docs[n_train:n_train + n_val], docs[n_train + n_val:]


def read_documents(path: str | Path) -> list[str]:
    """Read documents from a .txt file or a directory of .txt files.

    Inside one file, documents are separated by DOC_SEPARATOR if present,
    otherwise blank lines separate paragraph-sized documents.
    """
    path = Path(path)
    files = sorted(path.rglob("*.txt")) if path.is_dir() else [path]
    documents: list[str] = []
    for file in files:
        text = file.read_text(encoding="utf-8", errors="replace")
        parts = text.split(DOC_SEPARATOR) if DOC_SEPARATOR.strip() in text \
            else re.split(r"\n\s*\n", text)
        documents.extend(normalize_text(p) for p in parts if p.strip())
    return [d for d in documents if d]


def iter_documents(path: str | Path):
    """Yield normalized documents, streaming large separator-delimited files.

    The cleaned Bengali Wikipedia corpus is over a gigabyte; loading it
    whole (read_documents) can exhaust memory, so large files are read in
    chunks and split on DOC_SEPARATOR as they arrive.
    """
    path = Path(path)
    if path.is_dir():
        yield from read_documents(path)
        return
    with path.open(encoding="utf-8", errors="replace") as fh:
        first = fh.read(1 << 20)
        if DOC_SEPARATOR.strip() not in first:
            yield from read_documents(path)  # small / blank-line separated
            return
        buffer = first
        while True:
            while DOC_SEPARATOR in buffer:
                part, buffer = buffer.split(DOC_SEPARATOR, 1)
                if part.strip():
                    yield normalize_text(part)
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            buffer += chunk
        if buffer.strip():
            yield normalize_text(buffer)


def load_splits(data_path: str | Path, seed: int = 42):
    """Return (train, val, test) document lists.

    If `data_path` is a processed directory containing train.txt/val.txt/
    test.txt, those exact splits are used; otherwise the raw documents are
    cleaned, de-duplicated and split here.
    """
    path = Path(data_path)
    if path.is_dir() and (path / "train.txt").exists():
        # train*.txt / val*.txt / test*.txt: a split may be stored as
        # several part files (e.g. train.txt, train_part2.txt) when one
        # file would be too large to move around.
        def read_split(name: str) -> list[str]:
            docs: list[str] = []
            for file in sorted(path.glob(f"{name}*.txt")):
                docs.extend(read_documents(file))
            return docs
        return read_split("train"), read_split("val"), read_split("test")
    docs = dedupe_documents(read_documents(path))
    return split_documents(docs, seed=seed)


def corpus_stats(documents: list[str]) -> dict:
    text = "\n".join(documents)
    return {
        "documents": len(documents),
        "characters": len(text),
        "utf8_bytes": len(text.encode("utf-8")),
        "words": len(text.split()),
        "bengali_ratio": round(bengali_ratio(text), 4),
    }
