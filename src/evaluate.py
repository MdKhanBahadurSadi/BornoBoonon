"""Evaluation: perplexity, bits-per-byte, n-gram baseline, samples.

    python -m src.evaluate --checkpoint artifacts/tiny/best.pt \
        --data data/sample/bengali_sample.txt --out artifacts/tiny/evaluation

Metrics (proposal section 6):
- Perplexity = exp(cross-entropy) on the held-out test split; lower is better.
- Bits per byte = total NLL in bits / UTF-8 bytes of the test text. Unlike
  per-token perplexity it stays comparable across different tokenizers.
- A smoothed trigram baseline on identical token ids for reference.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import load_splits
from .generate import complete_text, load_model
from .ngram import NGramLM
from .train import encode_documents

PROMPTS = ["বাংলা ভাষা", "বাংলাদেশ নদীমাতৃক দেশ।", "খুলনা শহরে", "বিজ্ঞান আমাদের"]


@torch.no_grad()
def sequence_nll(model, ids, context_length: int, device) -> tuple[float, int]:
    """Total next-token NLL (nats) and token count over non-overlapping windows."""
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(ids) - 1, context_length):
        window = ids[start:start + context_length + 1]
        if len(window) < 2:
            break
        x = torch.tensor([window[:-1]], dtype=torch.long, device=device)
        y = torch.tensor(window[1:], dtype=torch.long, device=device)
        logits, _ = model(x)
        total += F.cross_entropy(logits[0], y, reduction="sum").item()
        count += len(y)
    return total, count


def evaluate(checkpoint: str, data_path: str, out_dir: str | None = None,
             tokenizer_path: str | None = None, device_name: str | None = None) -> dict:
    model, tokenizer, device = load_model(checkpoint, tokenizer_path, device_name)
    train_docs, _, test_docs = load_splits(data_path, seed=model.cfg.seed)
    train_ids = encode_documents(tokenizer, train_docs).tolist()
    test_ids = encode_documents(tokenizer, test_docs).tolist()
    test_bytes = len("\n".join(test_docs).encode("utf-8"))

    nll, count = sequence_nll(model, test_ids, model.cfg.context_length, device)
    loss = nll / count
    baseline = NGramLM(n=3, alpha=0.1, vocab_size=tokenizer.vocab_size).train(train_ids)
    baseline_ppl = baseline.perplexity(test_ids)
    samples = {p: complete_text(model, tokenizer, device, p, max_new_tokens=60,
                                temperature=0.8, seed=42) for p in PROMPTS}
    result = {
        "checkpoint": checkpoint,
        "parameters": model.count_parameters(),
        "vocab_size": tokenizer.vocab_size,
        "test_tokens": count,
        "test_utf8_bytes": test_bytes,
        "transformer": {
            "loss": loss,
            "perplexity": math.exp(loss),
            "bits_per_byte": nll / math.log(2) / test_bytes,
        },
        "trigram_baseline": {"perplexity": baseline_ppl},
        "samples": samples,
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluation.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        lines = [
            "# BornoBoonon evaluation", "",
            f"- Checkpoint: `{checkpoint}`",
            f"- Parameters: {result['parameters']:,} | Vocab: {tokenizer.vocab_size}",
            f"- Test tokens: {count:,} | Test bytes: {test_bytes:,}", "",
            "| Model | Loss | Perplexity | Bits/byte |",
            "|---|---|---|---|",
            f"| Transformer | {loss:.4f} | {math.exp(loss):.2f} | "
            f"{result['transformer']['bits_per_byte']:.3f} |",
            f"| Trigram baseline | - | {baseline_ppl:.2f} | - |", "",
            "## Generated samples", "",
        ]
        for prompt, text in samples.items():
            lines += [f"**Prompt:** {prompt}", "", f"> {text}", ""]
        (out / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a BornoBoonon checkpoint")
    ap.add_argument("--checkpoint", default="artifacts/tiny/best.pt")
    ap.add_argument("--data", default="data/sample/bengali_sample.txt")
    ap.add_argument("--out", default="artifacts/tiny/evaluation")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    result = evaluate(args.checkpoint, args.data, args.out, args.tokenizer, args.device)
    t, b = result["transformer"], result["trigram_baseline"]
    print(f"Transformer  loss {t['loss']:.4f} | ppl {t['perplexity']:.2f} "
          f"| bits/byte {t['bits_per_byte']:.3f}")
    print(f"Trigram base ppl {b['perplexity']:.2f}")
    for prompt, text in result["samples"].items():
        print(f"\n[{prompt}] {text}")


if __name__ == "__main__":
    main()
