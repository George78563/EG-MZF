import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eg_mzf.evaluation.metrics import multilabel_metrics

class MetricsTest(unittest.TestCase):
    def test_macro_accuracy_definition(self):
        labels = np.array([[0, 1], [1, 0], [1, 1]])
        probabilities = np.array([[0.1, 0.9], [0.8, 0.2], [0.7, 0.8]])
        result = multilabel_metrics(labels, probabilities, np.array([0.5, 0.5]))
        self.assertEqual(result["Accuracy_macro"], 1.0)

if __name__ == "__main__":
    unittest.main()
