import unittest

import numpy as np

from src.manual_backprop import ManualBigramLM, run_checks


class TestManualBackprop(unittest.TestCase):
    def test_gradient_checks_pass(self):
        results = run_checks()
        for name, err in results.items():
            self.assertLess(err, 1e-5, f"{name}: {err}")

    def test_manual_training_reduces_loss(self):
        rng = np.random.default_rng(0)
        model = ManualBigramLM(vocab_size=8, hidden=16, seed=0)
        inputs = rng.integers(0, 8, size=64)
        targets = (inputs + 1) % 8  # learnable deterministic rule
        first = model.loss_and_grads(inputs, targets)[0]
        for _ in range(200):
            model.sgd_step(inputs, targets, lr=0.5)
        last = model.loss_and_grads(inputs, targets)[0]
        self.assertLess(last, first * 0.5)


if __name__ == "__main__":
    unittest.main()
