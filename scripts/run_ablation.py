"""Ablation study (proposal section 6): vocabulary size and layer count.

Trains several small variants for a fixed step budget on the same data and
writes a comparison table. Short by default so it finishes on CPU; raise
--max-steps and point --data at data/processed for the real study.

    python scripts/run_ablation.py --data data/sample/bengali_sample.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import Config  # noqa: E402
from src.train import train  # noqa: E402

VARIANTS = [
    ("vocab-512, layers-2", {"vocab_size": 512, "n_layers": 2}),
    ("vocab-1024, layers-2", {"vocab_size": 1024, "n_layers": 2}),
    ("vocab-1024, layers-4", {"vocab_size": 1024, "n_layers": 4}),
    ("vocab-2048, layers-4", {"vocab_size": 2048, "n_layers": 4}),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="BornoBoonon ablation study")
    ap.add_argument("--config", default="configs/tiny.json")
    ap.add_argument("--data", default="data/sample/bengali_sample.txt")
    ap.add_argument("--out", default="artifacts/ablation")
    ap.add_argument("--max-steps", type=int, default=300)
    args = ap.parse_args()

    base = Config.from_json(args.config)
    rows = []
    for name, changes in VARIANTS:
        print(f"\n=== {name} ===")
        cfg = replace(base, max_steps=args.max_steps,
                      eval_interval=max(50, args.max_steps // 3), **changes)
        slug = name.replace(", ", "-").replace(" ", "-")
        metrics = train(cfg, args.data, str(Path(args.out) / slug), log=print)
        rows.append({"variant": name, **metrics})

    out = Path(args.out)
    (out / "ablation.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    lines = ["# Ablation: vocabulary size and layers", "",
             f"Fixed budget: {args.max_steps} steps, data: `{args.data}`", "",
             "| Variant | Params | Val loss | Val perplexity |",
             "|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['variant']} | {row['parameters']:,} | "
                     f"{row['best_val_loss']:.4f} | {row['best_val_perplexity']:.2f} |")
    (out / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
