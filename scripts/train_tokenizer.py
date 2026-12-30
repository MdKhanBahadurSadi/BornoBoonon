"""Train only the BPE tokenizer and inspect what it learns.

    python scripts/train_tokenizer.py --input data/processed/train.txt \
        --vocab-size 8000 --out data/processed/tokenizer.json

Large inputs are streamed and capped with --max-mb: BPE merges saturate
long before a Wikipedia-scale corpus is consumed, and training on the
whole thing can exhaust RAM.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import iter_documents  # noqa: E402
from src.tokenizer import BPETokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the BornoBoonon BPE tokenizer")
    ap.add_argument("--input", default="data/sample/bengali_sample.txt")
    ap.add_argument("--vocab-size", type=int, default=1024)
    ap.add_argument("--out", default="artifacts/tokenizer.json")
    ap.add_argument("--max-mb", type=float, default=30,
                    help="use at most this many MB of input (0 = all)")
    args = ap.parse_args()

    docs, used = [], 0
    for doc in iter_documents(args.input):
        used += len(doc.encode("utf-8"))
        if args.max_mb and used > args.max_mb * 1e6:
            break
        docs.append(doc)
    print(f"Tokenizer training subset: {len(docs):,} docs, {used / 1e6:.1f} MB")
    tokenizer = BPETokenizer.train(docs, args.vocab_size, verbose=True)
    tokenizer.save(args.out)
    print(f"Vocab {tokenizer.vocab_size} saved -> {args.out}")
    demo = "বর্ণবুনন বাংলা ভাষার একটি ছোট্ট মডেল।"
    ids = tokenizer.encode(demo)
    print(f"\n{demo}\n-> {len(ids)} tokens: {[tokenizer.describe_token(i) for i in ids]}")
    print(f"Round-trip OK: {tokenizer.decode(ids) == demo}")


if __name__ == "__main__":
    main()
