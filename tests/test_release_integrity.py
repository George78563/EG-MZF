import json
import unittest
from pathlib import Path

class ReleaseIntegrityTest(unittest.TestCase):
    def test_completion_marker(self):
        root = Path(__file__).resolve().parents[1]
        report = json.loads((root / "results/validation/release_validation_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["PUBLICATION_PACKAGE_COMPLETE"])

if __name__ == "__main__":
    unittest.main()
