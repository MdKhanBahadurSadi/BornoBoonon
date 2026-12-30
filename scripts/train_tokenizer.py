"""Train only the BPE tokenizer and inspect what it learns.

    python scripts/train_tokenizer.py --input data/sample/bengali_sample.txt \
        --vocab-size 1024 --out artifacts/tokenizer.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import read_documents  # noqa: E402
from src.tokenizer import BPETokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the BornoBoonon BPE tokenizer")
    ap.add_argument("--input", default="data/sample/bengali_sample.txt")
    ap.add_argument("--vocab-size", type=int, default=1024)
    ap.add_argument("--out", default="artifacts/tokenizer.json")
    args = ap.parse_args()

    docs = read_documents(args.input)
    tokenizer = BPETokenizer.train(docs, args.vocab_size, verbose=True)
    tokenizer.save(args.out)
    print(f"Vocab {tokenizer.vocab_size} saved -> {args.out}")
    demo = "বর্ণবুনন বাংলা ভাষার একটি ছোট্ট মডেল।"
    ids = tokenizer.encode(demo)
    print(f"\n{demo}\n-> {len(ids)} tokens: {[tokenizer.describe_token(i) for i in ids]}")
    print(f"Round-trip OK: {tokenizer.decode(ids) == demo}")


if __name__ == "__main__":
    main()
