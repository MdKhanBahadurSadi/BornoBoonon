import unittest

import torch

from src.config import Config
from src.data import (bengali_ratio, clean_wikitext, dedupe_documents,
                      normalize_text, split_documents)
from src.model import BornoBoononGPT
from src.ngram import NGramLM
from src.train import get_lr


def tiny_cfg(**kw):
    base = dict(vocab_size=300, context_length=32, d_model=64, n_layers=2,
                n_heads=4, d_ff=128, dropout=0.0, warmup_steps=10, max_steps=100)
    return Config(**{**base, **kw}).validate()


class TestModel(unittest.TestCase):
    def test_forward_and_loss(self):
        model = BornoBoononGPT(tiny_cfg())
        x = torch.randint(0, 300, (2, 16))
        logits, loss = model(x, x)
        self.assertEqual(logits.shape, (2, 16, 300))
        self.assertTrue(torch.isfinite(loss))

    def test_causal_mask_no_future_leak(self):
        torch.manual_seed(0)
        model = BornoBoononGPT(tiny_cfg()).eval()
        x = torch.randint(0, 300, (1, 12))
        changed = x.clone()
        changed[0, -1] = (changed[0, -1] + 1) % 300
        with torch.no_grad():
            a, _ = model(x)
            b, _ = model(changed)
        # Earlier positions must not see the changed future token.
        self.assertTrue(torch.allclose(a[0, :-1], b[0, :-1], atol=1e-5))

    def test_weight_tying_and_param_count(self):
        model = BornoBoononGPT(tiny_cfg())
        self.assertIs(model.head.weight, model.token_embedding.weight)
        self.assertGreater(model.count_parameters(), 0)

    def test_generate_greedy_and_sampling(self):
        model = BornoBoononGPT(tiny_cfg()).eval()
        prompt = torch.tensor([[1, 10, 20]])
        greedy = model.generate(prompt.clone(), 5, temperature=0)
        sampled = model.generate(prompt.clone(), 5, temperature=0.8, top_k=10, top_p=0.9)
        self.assertEqual(greedy.shape, (1, 8))
        self.assertEqual(sampled.shape, (1, 8))

    def test_default_config_param_count_near_proposal(self):
        cfg = Config.from_json("configs/default.json")
        params = BornoBoononGPT(cfg).count_parameters()
        self.assertTrue(6_000_000 < params < 7_500_000, params)

    def test_lr_schedule(self):
        cfg = tiny_cfg(learning_rate=1e-3, min_lr_ratio=0.1)
        self.assertLess(get_lr(0, cfg), get_lr(9, cfg))          # warm-up rises
        self.assertAlmostEqual(get_lr(99, cfg), 1e-4, places=6)  # cosine floor


class TestData(unittest.TestCase):
    def test_normalize_keeps_zwj(self):
        cleaned = normalize_text("ক্\u200cষ র্\u200dয  \r\n\r\n\r\nপরের লাইন")
        self.assertIn("\u200c", cleaned)  # ZWNJ
        self.assertIn("\u200d", cleaned)  # ZWJ

    def test_clean_wikitext(self):
        raw = "== ইতিহাস ==\n'''খুলনা''' [[রূপসা নদী|নদীর]] তীরে।{{তথ্যছক}}<ref>সূত্র</ref>"
        cleaned = clean_wikitext(raw)
        self.assertIn("খুলনা নদীর তীরে", cleaned)
        self.assertNotIn("{{", cleaned)
        self.assertNotIn("সূত্র", cleaned)

    def test_bengali_ratio_and_dedupe(self):
        self.assertGreater(bengali_ratio("বাংলা ভাষা সুন্দর"), 0.9)
        self.assertEqual(len(dedupe_documents(["একই লেখা", "একই  লেখা", "অন্য"])), 2)

    def test_split_by_document(self):
        docs = [f"নথি {i}" for i in range(100)]
        train, val, test = split_documents(docs, seed=1)
        self.assertEqual((len(train), len(val), len(test)), (90, 5, 5))
        self.assertFalse(set(train) & set(test))


class TestNGram(unittest.TestCase):
    def test_perplexity_better_than_uniform(self):
        ids = [1, 2, 3, 1, 2, 3, 1, 2, 4] * 20
        lm = NGramLM(n=3, alpha=0.1, vocab_size=10).train(ids)
        self.assertLess(lm.perplexity(ids), 10)  # uniform over vocab = 10


if __name__ == "__main__":
    unittest.main()
