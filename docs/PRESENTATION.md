# BornoBoonon — Presentation Outline (12 slides)

1. **Title** — বর্ণবুনন · BornoBoonon: Building a Bengali Language Model
   from Mathematical Foundations. Name, ID, supervisor.
2. **Motivation** — Language models are usually closed boxes. Bengali adds
   conjuncts, vowel signs and Unicode variants. We build one by hand to
   understand both the mathematics and the script.
3. **Objectives & scope** — BPE tokenizer, Transformer from scratch,
   manual backprop, AdamW training, perplexity evaluation, demo.
   Excluded: instruction tuning, chat, multimodality, distributed training.
4. **Pipeline** — Data → Cleaning → BPE → Embedding → Transformer decoder
   → Training → Evaluation → Demo (one diagram).
5. **Data** — Bengali Wikipedia (CC BY-SA), NFC normalization, markup
   removal, dedupe, 90/5/5 split *by document*; bundled sample corpus for
   the CPU demo run.
6. **Tokenizer** — Byte-level BPE: 256 bytes + specials, merge the most
   frequent pair, vocab 8,000, zero OOV. Show a live tokenization example.
7. **Model** — Pre-norm decoder blocks, causal multi-head attention
   equation, tied embeddings, config table, ~6.8M parameters.
8. **Manual backpropagation** — NumPy MLP + attention gradients, numerical
   gradient check results (< 1e-5 relative error).
9. **Training** — Cross-entropy objective, AdamW update rule, warm-up +
   cosine schedule, clipping, dropout, checkpointing, loss curve.
10. **Results** — Test perplexity and bits-per-byte vs. trigram baseline
    (table from `artifacts/tiny/evaluation/evaluation.md` for the demo
    run; replace with the full run when trained).
11. **Demo + ablation** — Live Gradio completion; vocabulary/layer
    ablation table and what it shows.
12. **Limitations & future work** — Small data/compute, repetition,
    possible bias; next steps: full Wikipedia training, larger context,
    instruction tuning, proper Bengali benchmarks. Questions.

Speaker notes: keep each slide to one claim; the demo and the gradient
check are the two moments that prove the work is real — rehearse both.
