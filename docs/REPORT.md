# বর্ণবুনন · BornoBoonon

## Building a Bengali Language Model from Mathematical Foundations

Submitted by: ______________________  ID: ____________
Supervisor: ______________________  Date: ____________

## Abstract

BornoBoonon is a small Bengali language model built by hand: a byte-level
BPE tokenizer, token and position embeddings, a decoder-only Transformer
with causal multi-head self-attention, manual backpropagation verified by
numerical gradient checks, AdamW optimization, and perplexity-based
evaluation. The goal is not to compete with large commercial models but
to understand and demonstrate how a GPT-style model works, including the
script-specific challenges of Bengali — rich inflection, vowel signs
(কার), conjuncts (যুক্তাক্ষর) and multiple Unicode representations.

## 1. Introduction

Most users meet language models as closed, pre-trained systems whose
inner workings are hidden. A transparent, small-scale Bengali model
offers a practical way to study both the mathematics of language
modelling and these script-specific problems. This report follows the
project proposal objective by objective and records what was built, how
it was verified, and what remains for the full-scale run.

## 2. Data

The pipeline (`src/data.py`) performs Unicode NFC normalization
(preserving ZWJ/ZWNJ, which are meaningful in conjuncts), MediaWiki
markup removal, Bengali-language filtering, exact de-duplication, and a
90/5/5 train/validation/test split **by document** to prevent leakage.
`scripts/download_wikipedia.py` fetches the Bengali Wikipedia dump
(CC BY-SA) and cleans it toward the proposal's 100–200 MB target;
`scripts/prepare_data.py` produces the splits and tokenizer.

For the verified demo run reported here, a bundled original Bengali
sample corpus (`data/sample/bengali_sample.txt`, ~27 KB, 60 paragraphs)
was used so the complete pipeline runs on CPU with no download. This is
a demonstration corpus, not the final training corpus.

## 3. Tokenizer

Byte-level BPE (`src/tokenizer.py`): the base vocabulary is all 256 byte
values plus `<pad>`, `<bos>`, `<eos>`, so no character is ever out of
vocabulary. Training repeatedly merges the most frequent adjacent pair
inside whitespace-delimited chunks until the target vocabulary
(8,000 for the full model, 1,024 for the demo run) is reached. Encoding
applies merges in learned rank order; decoding is lossless UTF-8.
Unit tests verify round-tripping of Bengali text, unseen characters,
emoji and mixed scripts.

## 4. Model

Pre-norm decoder-only Transformer (`src/model.py`), no ready-made
Transformer layers: token + position embeddings, 6 blocks (default
config) of causal multi-head self-attention
`softmax(QK^T/√d_k + M)V` and GELU feed-forward networks with residual
connections, final LayerNorm, and an output head tied to the token
embedding. Default configuration: vocabulary 8,000, context 256,
d_model 256, 8 heads, d_ff 1,024, ≈6.8M parameters. A unit test proves
the causal mask leaks no future information.

## 5. Manual backpropagation

`src/manual_backprop.py` derives gradients by hand in NumPy for (a) a
tanh MLP language model and (b) scaled dot-product attention
(gradients w.r.t. Q, K, V). Numerical gradient checks (central
differences) agree with the analytic gradients to max relative error
≈2.2×10⁻⁷ (MLP) and ≈5.7×10⁻⁹ (attention), far below the 10⁻⁵ pass
threshold. The manual model also demonstrably learns: training it with
plain SGD reduces its loss by more than half on a deterministic task.

## 6. Training

Next-token cross-entropy minimized with AdamW (decoupled weight decay,
applied to matrices only), linear warm-up plus cosine decay, gradient
clipping, dropout, mixed precision on GPU, best/last checkpointing,
resume support, and early stopping on validation loss (`src/train.py`).

Demo run: tiny config (vocab 1,024, context 128, d_model 128, 4 layers,
4 heads), 600 steps, batch 16, CPU. 
| Step | Train loss | Val loss | Val perplexity |
|---|---|---|---|
| 100 | 3.83 | 4.28 | 72.50 |
| 200 | 3.28 | **4.04** | **56.94** |
| 400 | 2.20 | 4.29 | 72.76 |
| 600 | 1.76 | 4.48 | 88.24 |

Validation loss bottoms out at step 200 and then rises while train loss
keeps falling — textbook overfitting on a 4,517-token training set, and
exactly why best-checkpoint saving and early stopping exist. The
best-validation checkpoint (`artifacts/tiny/best.pt`, 936,192 parameters)
is used for the metrics below. A second, demo checkpoint continued the
run to step 900 with dropout off (`configs/demo.json`): train loss fell
to 0.31 and completions became fluent Bengali fragments, at the cost of
held-out perplexity. Both checkpoints ship with the repo.

## 7. Evaluation

Held-out test perplexity, bits-per-byte (comparable across tokenizers),
an add-α smoothed trigram baseline trained on identical token ids, and
sampled continuations of fixed prompts (`src/evaluate.py`).

| Model | Test loss | Test perplexity | Bits/byte |
|---|---|---|---|
| Transformer (best-val, step 200) | 3.82 | **45.56** | **1.092** |
| Transformer (demo, step 900) | 4.96 | 142.13 | 1.417 |
| Trigram baseline (same tokens) | — | 367.72 | — |

Even on this tiny corpus the Transformer is roughly 8× less perplexed
than the trigram baseline. Absolute numbers will only become meaningful
at Wikipedia scale; the comparison methodology is the deliverable here.


Sample completions from the demo checkpoint (temperature 0.8):

> **বাংলা ভাষা** আমাদের মাতৃভাষা। এই ভাষায় কথা ভাষায় আমরা বলতে পারে।
> একটি জীবনের সবচেয়ে ভেতরের … খেজুরের রস … গাছে মাটি থাকে।

> **বাংলাদেশ নদীমাতৃক দেশ।** … বাংলাদেশের বেশি এখানে মনে ধরলে করে।
> ক্রিকেট সবচেয়ে … খেলা।

Qualitative review: correct Bengali words, punctuation and sentence
rhythm, with memorized openings and incoherent middles — precisely what
a 936k-parameter model trained on 27 KB should produce. No knowledge or
reasoning should be inferred from these samples.

## 8. Ablation

`scripts/run_ablation.py` trains vocabulary-size × layer-count variants
at a fixed step budget and writes the comparison table; bits-per-byte is
the right metric when vocabulary changes. The script is verified
end-to-end on a short budget; the full study belongs with the
Wikipedia-scale run.

## 9. Demo

`python app.py` serves a Gradio interface (prompt, token count,
temperature, top-k) with a dependency-free fallback web page when
Gradio is not installed. The shipped tiny checkpoint makes the demo work
immediately after `pip install -r requirements.txt`.

## 10. Limitations and risks

- The shipped checkpoint trained on ~27 KB of sample text: fluent
  fragments and repetition, no knowledge or reasoning.
- The full 6.8M model requires the Wikipedia corpus and GPU time; code,
  configs and pipeline are complete, the long run is future work.
- Base model only: no instruction tuning or chat alignment (as scoped).
- Output can be incorrect or biased; it is a research prototype and is
  presented as such. Wikipedia-derived data remains CC BY-SA.

## 11. Conclusion

Every proposal objective is implemented and tested: Bengali BPE
tokenizer, from-scratch Transformer, hand-derived and gradient-checked
backpropagation, AdamW training with checkpointing, perplexity /
bits-per-byte evaluation against an n-gram baseline, ablation tooling,
and a working demo. The remaining step to the full proposal model is
compute, not code: download the corpus, prepare the splits, and train
`configs/default.json` on a GPU.

## References

- Vaswani et al. (2017). Attention Is All You Need.
- Sennrich, Haddow & Birch (2016). Neural Machine Translation of Rare
  Words with Subword Units.
- Radford et al. (2019). Language Models are Unsupervised Multitask
  Learners.
- Loshchilov & Hutter (2019). Decoupled Weight Decay Regularization.
- Bengali Wikipedia (CC BY-SA), Wikimedia dumps.
