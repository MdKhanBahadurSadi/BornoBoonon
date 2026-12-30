"""Clean, de-duplicate, split (90/5/5 by document) and train the tokenizer.

    python scripts/prepare_data.py --input data/raw/bnwiki.txt \
        --out data/processed --vocab-size 8000 --max-mb 180

Large inputs are streamed document by document (the Bengali Wikipedia
dump cleans to several hundred MB), so memory stays bounded by the kept
sample, not the raw file. --sample-percent keeps a deterministic hash
sample of documents before the --max-mb cap is applied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import (DOC_SEPARATOR, corpus_stats, is_mostly_bengali,  # noqa: E402
                      iter_documents, split_documents)
from src.tokenizer import BPETokenizer  # noqa: E402



def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare BornoBoonon training data")
    ap.add_argument("--input", required=True, help="raw .txt file or folder")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=50)
    ap.add_argument("--sample-percent", type=float, default=100,
                    help="keep this %% of documents (deterministic hash sample)")
    ap.add_argument("--tokenizer-max-mb", type=float, default=30,
                    help="train the tokenizer on at most this many MB of the "
                         "train split (BPE merges saturate long before the "
                         "full corpus; full-corpus training can exhaust RAM)")
    ap.add_argument("--max-mb", type=float, default=0,
                    help="cap total corpus size (MB, 0 = no cap); documents are "
                         "shuffled with the seed first, so the cap is a random "
                         "sample, not just the first articles")
    args = ap.parse_args()

    docs, seen, read_count = [], set(), 0
    for doc in iter_documents(Path(args.input)):
        read_count += 1
        if len(doc) < args.min_chars or not is_mostly_bengali(doc):
            continue
        key = hashlib.sha1(re.sub(r"\s+", " ", doc).strip().encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        if args.sample_percent < 100 and int(key[:8], 16) % 10000 >= args.sample_percent * 100:
            continue
        docs.append(doc)
    print(f"Read {read_count:,} documents; kept {len(docs):,} after "
          f"Bengali/length filter, de-duplication and sampling", flush=True)
    if args.max_mb:
        random.Random(args.seed).shuffle(docs)
        kept, total = [], 0
        for doc in docs:
            total += len(doc.encode("utf-8"))
            if total > args.max_mb * 1e6:
                break
            kept.append(doc)
        docs = kept
        print(f"Capped at {args.max_mb:.0f} MB: {len(docs):,} documents", flush=True)

    train, val, test = split_documents(docs, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, split in [("train", train), ("val", val), ("test", test)]:
        (out / f"{name}.txt").write_text(DOC_SEPARATOR.join(split), encoding="utf-8")
        stats[name] = corpus_stats(split)
        print(f"{name}: {stats[name]['documents']:,} docs, "
              f"{stats[name]['utf8_bytes'] / 1e6:.2f} MB", flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    print(f"Training BPE tokenizer (vocab {args.vocab_size}) on the train split ...",
          flush=True)
    tokenizer_docs, used = [], 0
    for doc in train:
        used += len(doc.encode("utf-8"))
        if used > args.tokenizer_max_mb * 1e6:
            break
        tokenizer_docs.append(doc)
    print(f"Tokenizer training subset: {len(tokenizer_docs):,} docs, "
          f"{used / 1e6:.1f} MB", flush=True)
    tokenizer = BPETokenizer.train(tokenizer_docs, args.vocab_size, verbose=True)
    tokenizer.save(out / "tokenizer.json")
    print(f"Saved tokenizer (vocab {tokenizer.vocab_size}) and splits -> {out}")


if __name__ == "__main__":
    main()
