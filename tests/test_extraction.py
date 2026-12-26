import pytest

from extraction import (
    CoefficientCandidate,
    EvidenceQuote,
    candidate_from_dict,
    compute_regional_value,
    parse_llm_json,
    reconcile,
)


def test_parse_llm_json_with_fences():
    data = parse_llm_json(
        '```json\n{"value": 0.4, "unit": "доля"}\n```'
    )

    assert data["value"] == 0.4


def test_candidate_from_dict():
    candidate = candidate_from_dict(
        {
            "value": "0,35",
            "unit": "доля",
            "confidence": 2,
            "derivation": "из таблицы 2",
            "evidence": [
                {
                    "passage": 2,
                    "text": "вес равен 0,35",
                }
            ],
            "weights": {"x": 0.5},
        }
    )

    assert candidate.value == 0.35
    assert candidate.confidence == 1.0
    assert candidate.evidence[0].passage == 2
    assert candidate.weights["x"] == 0.5


def test_compute_regional_value():
    value, error = compute_regional_value(
        {"x": 0.6, "y": 0.4},
        {"x": 0.8, "y": 0.2},
    )

    assert error == ""
    assert value == pytest.approx(
        (0.6 * 0.8 + 0.4 * 0.2) / 1.0
    )


def test_reconcile_median_and_conflict():
    candidates = [
        CoefficientCandidate(
            value=0.2,
            confidence=0.5,
            origin="article",
            evidence=[
                EvidenceQuote(
                    text="a",
                    year=2020,
                )
            ],
        ),
        CoefficientCandidate(
            value=0.8,
            confidence=0.9,
            origin="regional",
            evidence=[
                EvidenceQuote(
                    text="b",
                    year=2024,
                )
            ],
        ),
    ]

    chosen, warnings, conflict = reconcile(
        candidates,
        "median",
        tolerance=0.05,
    )

    assert chosen is not None
    assert chosen.value == pytest.approx(0.5)
    assert conflict
    assert warnings

    chosen, _, _ = reconcile(candidates, "latest")

    assert chosen is not None
    assert chosen.value == 0.8

    chosen, _, _ = reconcile(
        candidates,
        "highest_confidence",
    )

    assert chosen is not None
    assert chosen.value == 0.8


def test_reconcile_no_values():
    chosen, warnings, conflict = reconcile(
        [CoefficientCandidate()]
    )

    assert chosen is None
    assert not conflict
    assert warnings
