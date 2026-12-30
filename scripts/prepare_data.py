"""Clean, de-duplicate, split (90/5/5 by document) and train the tokenizer.

    python scripts/prepare_data.py --input data/raw/bnwiki.txt \
        --out data/processed --vocab-size 8000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import (DOC_SEPARATOR, corpus_stats, dedupe_documents,  # noqa: E402
                      is_mostly_bengali, read_documents, split_documents)
from src.tokenizer import BPETokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare BornoBoonon training data")
    ap.add_argument("--input", required=True, help="raw .txt file or folder")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=50)
    args = ap.parse_args()

    docs = read_documents(args.input)
    print(f"Read {len(docs):,} documents")
    docs = [d for d in docs if len(d) >= args.min_chars and is_mostly_bengali(d)]
    print(f"After Bengali/length filter: {len(docs):,}")
    docs = dedupe_documents(docs)
    print(f"After de-duplication: {len(docs):,}")

    train, val, test = split_documents(docs, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, split in [("train", train), ("val", val), ("test", test)]:
        (out / f"{name}.txt").write_text(DOC_SEPARATOR.join(split), encoding="utf-8")
        stats[name] = corpus_stats(split)
        print(f"{name}: {stats[name]['documents']:,} docs, "
              f"{stats[name]['utf8_bytes'] / 1e6:.2f} MB")
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    print(f"Training BPE tokenizer (vocab {args.vocab_size}) on the train split ...")
    tokenizer = BPETokenizer.train(train, args.vocab_size, verbose=True)
    tokenizer.save(out / "tokenizer.json")
    print(f"Saved tokenizer (vocab {tokenizer.vocab_size}) and splits -> {out}")


if __name__ == "__main__":
    main()
