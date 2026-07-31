import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eg_mzf.data.evidence import compute_evidence_statistics

class EvidenceTest(unittest.TestCase):
    def test_padding_is_ignored(self):
        probability = np.array([[[0.2, 0.8, 99.0]]], dtype=np.float32)
        positive = np.array([[[0.1, 0.7, 99.0]]], dtype=np.float32)
        negative = np.array([[[0.3, 0.2, -99.0]]], dtype=np.float32)
        mask = np.array([[True, True, False]])
        score = np.array([[0.5]], dtype=np.float32)
        result = compute_evidence_statistics(score, positive, negative, probability, mask)
        self.assertAlmostEqual(float(result[0, 0, 0]), 0.5)
        self.assertAlmostEqual(float(result[0, 0, 1]), 0.8)
        self.assertAlmostEqual(float(result[0, 0, 2]), 0.2)

if __name__ == "__main__":
    unittest.main()
