import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eg_mzf.fusion.models import EvidenceGatedFusion

class FusionFormulaTest(unittest.TestCase):
    def test_formula_and_shapes(self):
        torch.manual_seed(7)
        model = EvidenceGatedFusion(768, 5, "full").eval()
        melp = torch.randn(2, 768)
        evidence = torch.randn(2, 5, 10)
        score = torch.full((2, 5), 0.5)
        with torch.inference_mode():
            details = model.details(melp, evidence, score)
        self.assertEqual(tuple(details["final_logits"].shape), (2, 5))
        self.assertTrue(torch.allclose(details["final_logits"], details["melp_logits"], atol=1e-7))
        self.assertTrue(bool(((details["evidence_gates"] >= 0) & (details["evidence_gates"] <= 1)).all()))

if __name__ == "__main__":
    unittest.main()
