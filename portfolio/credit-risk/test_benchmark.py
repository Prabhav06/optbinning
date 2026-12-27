import json
from pathlib import Path
import unittest


class Snapshot(unittest.TestCase):
    def test_validation_report(self):
        data = json.loads(Path(__file__).with_name('german.json').read_text())
        self.assertEqual((data['rows'], data['folds']), (1000,5))
        self.assertEqual(len(data['mean_abs_shap_log_odds']),4)
        for model in ('logistic','woe_logistic','xgboost'):
            self.assertTrue(all(0 <= v <= 1 for v in data['metrics'][model].values()))
