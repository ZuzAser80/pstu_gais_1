import unittest

from extraction import (
    CoefficientCandidate,
    EvidenceQuote,
    candidate_from_dict,
    compute_regional_value,
    parse_llm_json,
    reconcile,
)


class ExtractionTests(unittest.TestCase):
    def test_parse_llm_json_with_fences(self):
        data = parse_llm_json('```json\n{"value": 0.4, "unit": "доля"}\n```')
        self.assertEqual(data["value"], 0.4)

    def test_candidate_from_dict(self):
        candidate = candidate_from_dict({
            "value": "0,35", "unit": "доля", "confidence": 2,
            "derivation": "из таблицы 2",
            "evidence": [{"passage": 2, "text": "вес равен 0,35"}],
            "weights": {"x": 0.5},
        })
        self.assertEqual(candidate.value, 0.35)
        self.assertEqual(candidate.confidence, 1.0)
        self.assertEqual(candidate.evidence[0].passage, 2)
        self.assertEqual(candidate.weights["x"], 0.5)

    def test_compute_regional_value(self):
        value, error = compute_regional_value(
            {"x": 0.6, "y": 0.4}, {"x": 0.8, "y": 0.2}
        )
        self.assertEqual(error, "")
        self.assertAlmostEqual(value, (0.6 * 0.8 + 0.4 * 0.2) / 1.0)

    def test_reconcile_median_and_conflict(self):
        candidates = [
            CoefficientCandidate(value=0.2, confidence=0.5, origin="article",
                                 evidence=[EvidenceQuote(text="a", year=2020)]),
            CoefficientCandidate(value=0.8, confidence=0.9, origin="regional",
                                 evidence=[EvidenceQuote(text="b", year=2024)]),
        ]
        chosen, warnings, conflict = reconcile(candidates, "median", tolerance=0.05)
        self.assertAlmostEqual(chosen.value, 0.5)
        self.assertTrue(conflict)
        self.assertTrue(warnings)

        chosen, _, _ = reconcile(candidates, "latest")
        self.assertEqual(chosen.value, 0.8)
        chosen, _, _ = reconcile(candidates, "highest_confidence")
        self.assertEqual(chosen.value, 0.8)

    def test_reconcile_no_values(self):
        chosen, warnings, conflict = reconcile([CoefficientCandidate()])
        self.assertIsNone(chosen)
        self.assertFalse(conflict)
        self.assertTrue(warnings)


if __name__ == "__main__":
    unittest.main()
