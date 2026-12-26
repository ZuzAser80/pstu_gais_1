import pytest

from formula import FormulaSpec


SPEC = {
    "name": "test",
    "expression": "k1*x + k2*y",
    "inputs": ["x", "y"],
    "coefficients": {
        "k1": {
            "source": "article",
            "min": 0,
            "max": 1,
            "sign": "nonnegative",
            "indicators": ["x"],
            "tolerance": 0.05,
        },
        "k2": {
            "source": "both",
            "min": 0,
            "max": 1,
            "indicators": ["y"],
        },
    },
    "constraints": [
        {
            "type": "sum_to",
            "coefficients": ["k1", "k2"],
            "value": 1.0,
            "tolerance": 0.01,
        },
        {
            "type": "order",
            "left": "k1",
            "operator": ">=",
            "right": "k2",
        },
    ],
}


def test_from_dict_and_evaluate():
    spec = FormulaSpec.from_dict(SPEC)

    assert spec.coefficient_names() == ("k1", "k2")
    assert spec.required_indicators() == {"x", "y"}

    result = spec.evaluate(
        {
            "k1": 0.25,
            "k2": 0.75,
            "x": 0.6,
            "y": 0.4,
        }
    )

    assert result == pytest.approx(0.45)


def test_rejects_unsafe_expression():
    data = dict(
        SPEC,
        expression="__import__('os').system('echo bad')",
    )

    with pytest.raises(ValueError):
        FormulaSpec.from_dict(data)


def test_rejects_unknown_variable():
    data = dict(
        SPEC,
        expression="k1*x + missing",
    )

    with pytest.raises(ValueError):
        FormulaSpec.from_dict(data)


def test_validation():
    spec = FormulaSpec.from_dict(SPEC)

    assert spec.check_values(
        {"k1": 0.6, "k2": 0.4}
    ) == []

    errors = spec.check_values(
        {"k1": 0.1, "k2": 0.6}
    )

    assert any("sum(" in error for error in errors)

    errors = spec.check_values(
        {"k1": -0.2, "k2": 1.2}
    )

    assert any("below min" in error for error in errors)
    assert any("above max" in error for error in errors)


def test_missing_value():
    spec = FormulaSpec.from_dict(SPEC)

    with pytest.raises(ValueError):
        spec.evaluate(
            {
                "k1": 0.5,
                "x": 1,
                "y": 1,
            }
        )
