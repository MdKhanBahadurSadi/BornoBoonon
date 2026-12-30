# Experiments

## Reproducing the demo run

```bash
python -m src.train --config configs/tiny.json \
    --data data/sample/bengali_sample.txt --out artifacts/tiny
python -m src.evaluate --checkpoint artifacts/tiny/best.pt \
    --data data/sample/bengali_sample.txt
```

Outputs: `artifacts/tiny/metrics.json`, `history.jsonl` (loss curve data),
`evaluation/evaluation.md` (perplexity, bits-per-byte, trigram baseline,
samples). Results from the run shipped with this repo are recorded in
`docs/REPORT.md`.

## Ablation (vocabulary size × layers)

```bash
python scripts/run_ablation.py --data data/sample/bengali_sample.txt --max-steps 300
# real study:
python scripts/run_ablation.py --data data/processed --max-steps 5000
```

Writes `artifacts/ablation/ablation.md`. Interpretation guide: larger
vocabularies shorten sequences (each token carries more text) but spread
training signal over more embeddings; more layers add capacity but need
more data/steps to pay off. Compare **bits-per-byte**, not raw perplexity,
when vocabulary size changes.

## Baseline

The trigram baseline (`src/ngram.py`, add-0.1 smoothing) is trained on the
identical token ids inside `src.evaluate`, so its perplexity is directly
comparable with the Transformer's on the same test split. A smaller
Transformer baseline is `configs/small.json` (4 layers, vocab 4,000).

## Full run checklist

1. `python scripts/download_wikipedia.py` (CC BY-SA)
2. `python scripts/prepare_data.py --input data/raw/bnwiki.txt --vocab-size 8000`
3. Train `configs/default.json` on GPU; watch `history.jsonl`
4. `python -m src.evaluate --data data/processed`
5. Record perplexity / bits-per-byte / samples in `docs/REPORT.md`,
   replacing the demo-run table.
