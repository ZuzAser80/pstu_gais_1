import unittest

from formula import FormulaSpec


SPEC = {
    "name": "test",
    "expression": "k1*x + k2*y",
    "inputs": ["x", "y"],
    "coefficients": {
        "k1": {"source": "article", "min": 0, "max": 1, "sign": "nonnegative",
               "indicators": ["x"], "tolerance": 0.05},
        "k2": {"source": "both", "min": 0, "max": 1, "indicators": ["y"]},
    },
    "constraints": [
        {"type": "sum_to", "coefficients": ["k1", "k2"], "value": 1.0, "tolerance": 0.01},
        {"type": "order", "left": "k1", "operator": ">=", "right": "k2"},
    ],
}


class FormulaSpecTests(unittest.TestCase):
    def test_from_dict_and_evaluate(self):
        spec = FormulaSpec.from_dict(SPEC)
        self.assertEqual(spec.coefficient_names(), ("k1", "k2"))
        self.assertEqual(spec.required_indicators(), {"x", "y"})
        self.assertAlmostEqual(
            spec.evaluate({"k1": 0.25, "k2": 0.75, "x": 0.6, "y": 0.4}), 0.45
        )

    def test_rejects_unsafe_expression(self):
        data = dict(SPEC, expression="__import__('os').system('echo bad')")
        with self.assertRaises(ValueError):
            FormulaSpec.from_dict(data)

    def test_rejects_unknown_variable(self):
        data = dict(SPEC, expression="k1*x + missing")
        with self.assertRaises(ValueError):
            FormulaSpec.from_dict(data)

    def test_validation(self):
        spec = FormulaSpec.from_dict(SPEC)
        self.assertEqual(spec.check_values({"k1": 0.6, "k2": 0.4}), [])
        errors = spec.check_values({"k1": 0.1, "k2": 0.6})
        self.assertTrue(any("sum(" in error for error in errors))
        errors = spec.check_values({"k1": -0.2, "k2": 1.2})
        self.assertTrue(any("below min" in error for error in errors))
        self.assertTrue(any("above max" in error for error in errors))

    def test_missing_value(self):
        spec = FormulaSpec.from_dict(SPEC)
        with self.assertRaises(ValueError):
            spec.evaluate({"k1": 0.5, "x": 1, "y": 1})


if __name__ == "__main__":
    unittest.main()
