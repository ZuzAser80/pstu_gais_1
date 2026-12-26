import json

import pytest

from regions import load_regions, parse_number, validate_regions


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        pytest.param("0,62", 0.62, id="comma-decimal"),
        pytest.param("12 %", 12.0, id="percentage"),
        pytest.param("н/д", None, id="not-available"),
    ],
)
def test_parse_number(raw_value, expected):
    assert parse_number(raw_value) == expected


def test_load_csv(tmp_path):
    path = tmp_path / "regions.csv"

    path.write_text(
        "region_id,name,trust_index,education_index\n"
        'msk,Москва,"0,62",0.78\n',
        encoding="utf-8",
    )

    regions = load_regions(path)

    assert len(regions) == 1
    assert regions[0].id == "msk"
    assert regions[0].get("trust_index") == 0.62

    assert (
        "trust_index=0.62"
        in regions[0].profile(["trust_index"])
    )


def test_load_json_and_validate(tmp_path):
    path = tmp_path / "regions.json"

    path.write_text(
        json.dumps(
            {
                "regions": [
                    {
                        "id": "spb",
                        "name": "Санкт-Петербург",
                        "x": 0.4,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    regions = load_regions(path)

    assert regions[0].name == "Санкт-Петербург"
    assert validate_regions(regions, ["x"]) == []

    errors = validate_regions(regions, ["x", "y"])

    assert "spb" in errors[0]
