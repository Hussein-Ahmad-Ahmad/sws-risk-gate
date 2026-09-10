import unittest

import numpy as np

from risk_aware_sws import RiskAwareGate, evaluate_stream


class RiskAwareGateTests(unittest.TestCase):
    def test_weights_use_only_previous_updates(self) -> None:
        gate = RiskAwareGate(alpha=1.0, beta=1.0)
        before, _ = gate.weights()
        gate.update((1.0, 3.0))
        after, _ = gate.weights()
        np.testing.assert_allclose(before, [0.5, 0.5])
        self.assertGreater(after[0], after[1])

    def test_distress_uses_equal_weights(self) -> None:
        gate = RiskAwareGate(alpha=1.0, beta=2.0, distress_threshold=0.5)
        gate.update((0.6, 0.7))
        weights, fallback = gate.weights()
        self.assertTrue(fallback)
        np.testing.assert_allclose(weights, [0.5, 0.5])

    def test_evaluate_stream_returns_metrics(self) -> None:
        predictions = np.array([[[[0.0]], [[2.0]]], [[[0.0]], [[2.0]]]])
        targets = np.array([[[0.0]], [[0.0]]])
        metrics = evaluate_stream(predictions, targets, RiskAwareGate(alpha=1.0, beta=2.0))
        self.assertGreaterEqual(metrics.mae, 0.0)
        self.assertEqual(len(metrics.mean_weights), 2)


if __name__ == "__main__":
    unittest.main()
