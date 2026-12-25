import unittest
import numpy as np
from risk import sample, features, cost, psi, run


class RiskTests(unittest.TestCase):
    def test_future_ignored(self):
        a, h = sample(10)
        before = features(a, h)
        h.loc[len(h)] = [0, 0, 999, 1]
        self.assertTrue(features(a, h).equals(before))

    def test_missing_month(self):
        a, h = sample(10)
        with self.assertRaises(ValueError):
            features(a, h.iloc[1:])

    def test_cost_and_drift(self):
        self.assertEqual(cost(np.array([1,0]), np.array([.1,.5]), .5), 3)
        self.assertEqual(psi(range(20), range(20)), 0)

    def test_end_to_end(self):
        self.assertTrue(0 < run()['boosted']['auc'] < 1)
