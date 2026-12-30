# BornoBoonon — Architecture and Mathematics

## 1. Byte-level BPE tokenizer

Text is first encoded as UTF-8 bytes. The base vocabulary is the 256 byte
values plus three specials (`<pad>`, `<bos>`, `<eos>`), so **no character
can ever be out of vocabulary** — important for Bengali conjuncts
(যুক্তাক্ষর), vowel signs (কার), and the multiple Unicode spellings of
visually identical text. Training counts adjacent pairs inside
whitespace-delimited chunks and repeatedly merges the most frequent pair:

```
merge* = argmax over pairs (a,b) of count(a,b)
```

Each merge creates one new token; 8,000 − 259 = 7,741 merges give the
proposal vocabulary. Encoding applies merges in learned rank order;
decoding concatenates token bytes and UTF-8-decodes, which is lossless.

## 2. Embeddings

For token ids `x_1..x_T`, the input representation is

```
h^0_t = E[x_t] + P[t]
```

with token embedding `E ∈ R^(V×d)` and learned position embedding
`P ∈ R^(256×d)`, `d = 256` in the default config.

## 3. Causal multi-head self-attention

Each head projects `Q = XW_Q`, `K = XW_K`, `V = XW_V` and computes

```
Attention(Q, K, V) = softmax(Q K^T / √d_k + M) V
```

`M` is the causal mask: `M_ij = 0` for `j ≤ i`, `−∞` for `j > i`, so a
position can never see future tokens (verified by a unit test that changes
the last token and checks earlier outputs are unchanged). The `1/√d_k`
scaling keeps dot products at unit-ish variance so softmax gradients do
not vanish. 8 heads with `d_k = 32` run in parallel; their outputs are
concatenated and projected back to `d`.

## 4. Transformer block (pre-norm)

```
x ← x + Attention(LayerNorm(x))
x ← x + FFN(LayerNorm(x)),   FFN(z) = GELU(z W_1) W_2
```

Pre-norm (normalizing *inside* the residual branch) trains more stably
than post-norm at this scale. Residual connections give gradients a direct
path to early layers. After 6 blocks, a final LayerNorm and a linear head
produce logits over the vocabulary. The head weight is **tied** to the
token embedding (`W_head = E`), saving `V·d ≈ 2.0M` parameters and
regularizing both.

Parameter count (default config): embeddings 8,000×256 ≈ 2.05M, position
65k, per block ≈ 0.79M × 6 ≈ 4.72M → **≈ 6.8M total**.

## 5. Objective and backpropagation

Next-token cross-entropy:

```
L = −(1/N) Σ_t log p(x_{t+1} | x_1, …, x_t)
```

PyTorch autograd computes gradients for the full model. To *derive* and
verify backpropagation by hand, `src/manual_backprop.py` implements in
NumPy (a) a tanh MLP language model and (b) the attention operation, with
analytic gradients checked against central differences
`(f(x+ε) − f(x−ε)) / 2ε`. Both checks pass with max relative error
below 1e-5 (typically ~1e-7). Key local gradients used:

- Softmax + cross-entropy: `∂L/∂logits = (p − one_hot(y)) / N`
- `tanh`: `∂/∂z = 1 − tanh²(z)`
- Softmax Jacobian: `dS = W ⊙ (dW − Σ(dW ⊙ W))` row-wise
- Matmul: if `Y = AB` then `dA = dY B^T`, `dB = A^T dY`

## 6. AdamW optimization

```
m ← β1 m + (1−β1) g            v ← β2 v + (1−β2) g²
m̂ = m / (1−β1^t)               v̂ = v / (1−β2^t)
θ ← θ − η ( m̂ / (√v̂ + ε) + λθ )
```

AdamW decouples weight decay `λθ` from the adaptive gradient step
(Loshchilov & Hutter, 2019). Training also uses linear LR warm-up,
cosine decay to 10% of peak, gradient clipping at norm 1.0, dropout 0.1,
mixed precision on GPU, checkpointing (best + last), and early stopping
on validation loss. Weight decay is applied to matrices only, not to
biases or norm gains.

## 7. Evaluation

- **Perplexity** `= exp(L)` on the held-out test split. Lower is better;
  it reads as "the model is as unsure as if choosing uniformly among
  this many tokens".
- **Bits per byte** `= total NLL (bits) / UTF-8 bytes of test text`.
  Per-token perplexity is not comparable across tokenizers (a bigger
  vocabulary makes each token carry more text); bits-per-byte is.
- **Baseline:** an add-α smoothed trigram model trained on the identical
  token ids, so the comparison is apples-to-apples.
- **Ablation:** vocabulary size × layer count at a fixed step budget
  (`scripts/run_ablation.py`).
- **Qualitative:** sampled continuations of fixed Bengali prompts,
  reviewed for grammar, spelling and coherence.

## 8. Bengali-specific notes

- Unicode **NFC** normalization merges equivalent spellings before
  tokenization, while ZWJ/ZWNJ are preserved because they change
  conjunct rendering.
- Byte-level BPE never splits a character into an unknown token; frequent
  Bengali morphemes (e.g. common suffixes and conjuncts) naturally become
  single merged tokens as vocabulary grows.
- Document-level splitting prevents near-duplicate articles leaking
  between train and test, which would flatter perplexity.
