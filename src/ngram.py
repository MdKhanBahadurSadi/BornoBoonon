"""Smoothed n-gram baseline (proposal section 6).

A classical baseline trained on the *same* token ids as the Transformer,
so perplexities are directly comparable. Add-alpha smoothing keeps every
continuation possible:

    P(w | context) = (count(context, w) + alpha) / (count(context) + alpha * V)
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict


class NGramLM:
    def __init__(self, n: int = 3, alpha: float = 0.1, vocab_size: int = 8000):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n, self.alpha, self.vocab_size = n, alpha, vocab_size
        self.counts: dict[tuple, Counter] = defaultdict(Counter)
        self.context_totals: Counter = Counter()

    def train(self, ids) -> "NGramLM":
        ids = list(ids)
        for i in range(len(ids)):
            context = tuple(ids[max(0, i - (self.n - 1)):i]) if self.n > 1 else ()
            self.counts[context][ids[i]] += 1
            self.context_totals[context] += 1
        return self

    def log_prob(self, context, token: int) -> float:
        context = tuple(context[-(self.n - 1):]) if self.n > 1 else ()
        count = self.counts.get(context, {}).get(token, 0)
        total = self.context_totals.get(context, 0)
        return math.log((count + self.alpha) / (total + self.alpha * self.vocab_size))

    def perplexity(self, ids) -> float:
        ids = list(ids)
        if len(ids) < 2:
            raise ValueError("need at least 2 tokens to score")
        total = sum(self.log_prob(ids[:i], ids[i]) for i in range(1, len(ids)))
        return math.exp(-total / (len(ids) - 1))
