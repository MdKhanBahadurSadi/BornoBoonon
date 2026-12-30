# বর্ণবুনন · BornoBoonon

**Building a Bengali Language Model from Mathematical Foundations**

নিজের হাতে বানানো একটি ছোট্ট বাংলা Language Model — BPE tokenizer, embeddings,
causal multi-head self-attention, Transformer blocks, manual backpropagation,
AdamW training, perplexity evaluation আর demo — সবই scratch থেকে, কোনো
ready-made Transformer layer ছাড়া। লক্ষ্য বড় commercial model-এর সঙ্গে পাল্লা
দেওয়া নয়; লক্ষ্য হলো GPT-style model ভেতরে ভেতরে কীভাবে কাজ করে, তা
গণিতসহ বোঝা ও দেখানো।

## Quick start (Windows / macOS / Linux)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s tests -v          # 19 tests
python -m src.manual_backprop                    # gradient checks
python -m src.train --config configs/tiny.json \
    --data data/sample/bengali_sample.txt --out artifacts/tiny
python -m src.generate --prompt "বাংলা ভাষা"   # uses artifacts/demo/checkpoint.pt
python -m src.evaluate --checkpoint artifacts/tiny/best.pt \
    --data data/sample/bengali_sample.txt
python app.py                                    # demo (Gradio if installed)
```

Two pre-trained checkpoints ship with the local copy of this project
(they are binary files, so they are not stored in Git), so `generate` /
`evaluate` / `app.py` work immediately after installing requirements.
If you cloned from GitHub, first train the tiny model with the command
above (a few minutes on CPU), or continue it with `configs/demo.json`
for the demo checkpoint:

- `artifacts/tiny/best.pt` — best validation loss (step 200); use it for
  the evaluation numbers.
- `artifacts/demo/checkpoint.pt` — the same run continued to step 900
  with `configs/demo.json` (dropout off) so completions read as fluent
  Bengali fragments; it has partly memorized the sample corpus, so its
  held-out perplexity is worse. That trade-off is reported honestly in
  `docs/REPORT.md`.

Both were trained only on the bundled sample corpus — they demonstrate
the pipeline, they are not general Bengali models.

## Full model (proposal configuration)

| Setting | Value |
|---|---|
| Vocabulary | 8,000 byte-level BPE tokens |
| Context length | 256 tokens |
| Embedding dimension | 256 |
| Layers / attention heads | 6 / 8 |
| Feed-forward dimension | 1,024 |
| Parameters (tied output weights) | ~6.8 million |

```bash
python scripts/download_wikipedia.py --out data/raw/bnwiki.txt
python scripts/prepare_data.py --input data/raw/bnwiki.txt \
    --out data/processed --vocab-size 8000 \
    --min-chars 300 --sample-percent 15 --max-mb 180
python -m src.train --config configs/default.json \
    --data data/processed --out artifacts/default
python -m src.evaluate --checkpoint artifacts/default/best.pt --data data/processed
```

A single GPU (Colab / Kaggle / local) is recommended for the full model;
the tiny config trains on CPU in a few minutes.

## How the proposal maps to code

| Proposal objective | Where |
|---|---|
| Byte-level BPE tokenizer for Bengali, vocab 8,000, no OOV | `src/tokenizer.py`, `scripts/train_tokenizer.py` |
| Data cleaning, NFC, dedupe, 90/5/5 document split | `src/data.py`, `scripts/download_wikipedia.py`, `scripts/prepare_data.py` |
| Embeddings + causal multi-head attention + pre-norm blocks, no ready-made layers | `src/model.py` |
| Manual backpropagation + numerical gradient checks (NumPy) | `src/manual_backprop.py` |
| AdamW, warm-up + cosine decay, clipping, dropout, checkpointing, early stopping | `src/train.py` |
| Perplexity, bits-per-byte, trigram baseline, generated samples | `src/evaluate.py`, `src/ngram.py` |
| Ablation: vocabulary size and number of layers | `scripts/run_ablation.py` |
| Demo | `app.py`, `src/demo.py` (Gradio, with a no-dependency fallback) |
| Mathematics and derivations | `docs/ARCHITECTURE.md` |
| Report and presentation | `docs/REPORT.md`, `docs/PRESENTATION.md` |

## Project structure

```
BornoBoonon/
├── app.py                  # demo entry point
├── configs/                # tiny (CPU) / small / default (proposal) configs
├── data/sample/            # bundled Bengali sample corpus
├── docs/                   # proposal PDF, architecture, report, presentation
├── scripts/                # download, prepare, tokenizer, ablation
├── src/
│   ├── config.py  data.py  tokenizer.py  model.py
│   ├── train.py   evaluate.py  generate.py  demo.py
│   ├── ngram.py   manual_backprop.py
├── tests/                  # unittest suite (also runs under pytest)
└── artifacts/              # tiny/ best-val checkpoint, demo/ fluent checkpoint
```

## Limitations (honest ones)

- The included checkpoint saw only ~27 KB of sample text; expect fluent
  fragments and repetition, not knowledge or reasoning.
- The Wikipedia corpus is downloaded and prepared (180 MB capped sample of
  the 1.45 GB cleaned dump: 21,565 documents, 90/5/5 split, 8,000-vocab
  tokenizer at ~6.9 bytes/token; `data/processed/`, git-ignored). The full
  6.8M-parameter model still needs GPU time to train on it.
- This is a base (pre-trained) model: no instruction tuning or chat
  alignment, exactly as scoped in the proposal.
- Generated text can be wrong or biased; present it as a research prototype.

## References

- Vaswani et al. (2017). *Attention Is All You Need.*
- Sennrich, Haddow & Birch (2016). *Neural Machine Translation of Rare Words with Subword Units.*
- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners.*
- Loshchilov & Hutter (2019). *Decoupled Weight Decay Regularization.*
- Bengali Wikipedia, CC BY-SA (training corpus for the full model).
