"""Manual backpropagation in NumPy, verified by numerical gradient checks.

Proposal objective 3: derive backpropagation by hand and verify it on a
small NumPy model. Two pieces are implemented with analytic gradients:

1. A tiny neural bigram LM:  one-hot -> W1 -> tanh -> W2 -> softmax CE.
2. Scaled dot-product attention:  softmax(Q K^T / sqrt(d)) V,
   with gradients w.r.t. Q, K and V.

`gradient_check` compares analytic gradients against central differences
(f(x+e) - f(x-e)) / 2e; agreement to ~1e-6 relative error proves the
derivations. Run `python -m src.manual_backprop` to see the checks.
"""
from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class ManualBigramLM:
    """P(next | current) with a tanh hidden layer. Pure NumPy, manual grads."""

    def __init__(self, vocab_size: int, hidden: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, 0.5, (vocab_size, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 0.5, (hidden, vocab_size)),
            "b2": np.zeros(vocab_size),
        }

    def loss_and_grads(self, inputs: np.ndarray, targets: np.ndarray):
        """inputs/targets: (batch,) token ids. Returns (loss, grads)."""
        p, n = self.params, len(inputs)
        x = np.zeros((n, p["W1"].shape[0]))
        x[np.arange(n), inputs] = 1.0
        h_pre = x @ p["W1"] + p["b1"]
        h = np.tanh(h_pre)
        logits = h @ p["W2"] + p["b2"]
        probs = softmax(logits)
        loss = -np.log(probs[np.arange(n), targets] + 1e-12).mean()

        # Backward: dL/dlogits = (probs - one_hot(target)) / n
        dlogits = probs.copy()
        dlogits[np.arange(n), targets] -= 1.0
        dlogits /= n
        grads = {
            "W2": h.T @ dlogits,
            "b2": dlogits.sum(axis=0),
        }
        dh = dlogits @ p["W2"].T
        dh_pre = dh * (1.0 - h ** 2)              # tanh'
        grads["W1"] = x.T @ dh_pre
        grads["b1"] = dh_pre.sum(axis=0)
        return loss, grads

    def sgd_step(self, inputs, targets, lr: float = 0.1) -> float:
        loss, grads = self.loss_and_grads(inputs, targets)
        for name in self.params:
            self.params[name] -= lr * grads[name]
        return loss


def attention_forward(Q, K, V):
    """Returns (output, cache) for softmax(Q K^T / sqrt(d_k)) V."""
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    weights = softmax(scores)
    return weights @ V, (Q, K, V, weights)


def attention_backward(d_out, cache):
    """Analytic gradients of attention w.r.t. Q, K, V."""
    Q, K, V, weights = cache
    d_k = Q.shape[-1]
    d_weights = d_out @ V.T
    d_v = weights.T @ d_out
    # Softmax Jacobian: dS = W * (dW - sum(dW * W, axis=-1))
    d_scores = weights * (d_weights - (d_weights * weights).sum(axis=-1, keepdims=True))
    d_scores = d_scores / np.sqrt(d_k)
    d_q = d_scores @ K
    d_k_grad = d_scores.T @ Q
    return d_q, d_k_grad, d_v


def gradient_check(loss_fn, params: dict, grads: dict, eps: float = 1e-6) -> float:
    """Max relative error between analytic and numerical gradients."""
    worst = 0.0
    for name, param in params.items():
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            old = param[idx]
            param[idx] = old + eps
            plus = loss_fn()
            param[idx] = old - eps
            minus = loss_fn()
            param[idx] = old
            numeric = (plus - minus) / (2 * eps)
            analytic = grads[name][idx]
            denom = max(1e-8, abs(numeric) + abs(analytic))
            worst = max(worst, abs(numeric - analytic) / denom)
            it.iternext()
    return worst


def run_checks(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    # 1) Bigram LM
    model = ManualBigramLM(vocab_size=11, hidden=7, seed=seed)
    inputs = rng.integers(0, 11, size=9)
    targets = rng.integers(0, 11, size=9)
    _, grads = model.loss_and_grads(inputs, targets)
    err_lm = gradient_check(
        lambda: model.loss_and_grads(inputs, targets)[0], model.params, grads)
    # 2) Attention
    Q, K, V = (rng.normal(size=(5, 4)) for _ in range(3))
    d_out = rng.normal(size=(5, 4))
    _, cache = attention_forward(Q, K, V)
    d_q, d_k, d_v = attention_backward(d_out, cache)
    err_attn = gradient_check(
        lambda: float((attention_forward(Q, K, V)[0] * d_out).sum()),
        {"Q": Q, "K": K, "V": V}, {"Q": d_q, "K": d_k, "V": d_v})
    return {"bigram_lm_max_rel_error": err_lm, "attention_max_rel_error": err_attn}


if __name__ == "__main__":
    for name, err in run_checks().items():
        status = "PASS" if err < 1e-5 else "FAIL"
        print(f"{name}: {err:.3e}  [{status}]")
