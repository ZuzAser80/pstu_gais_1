#!/usr/bin/env python3
"""Loading and validation of per-region sociological data (CSV or JSON)."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_ID_KEYS = ("region_id", "id", "region", "name", "region_name")
_NAME_KEYS = ("name", "region_name", "region", "region_id", "id")


def parse_number(value: Any) -> float | None:
    """Parse a number, accepting comma decimals, spaces and a percent sign."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("\u2212", "-")
    if not text or text.lower() in {"na", "n/a", "none", "null", "-"}:
        return None
    text = text.replace("%", "").replace("\u00a0", "").replace(" ", "").replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


@dataclass
class Region:
    id: str
    name: str
    data: dict[str, float] = field(default_factory=dict)
    raw: dict[str, str] = field(default_factory=dict)

    def get(self, indicator: str) -> float | None:
        return self.data.get(indicator)

    def profile(self, indicators) -> str:
        parts = [f"Регион: {self.name} (id={self.id})"]
        for key in indicators:
            value = self.get(key)
            parts.append(f"{key}={value if value is not None else 'нет данных'}")
        return " | ".join(parts)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "data": dict(self.data)}


def _normalise(record: dict[str, Any]) -> Region:
    lowered = {str(k).strip().lower(): v for k, v in record.items() if k is not None}
    region_id = ""
    for key in _ID_KEYS:
        if lowered.get(key) not in (None, ""):
            region_id = str(lowered[key]).strip()
            break
    if not region_id:
        raise ValueError(f"region row has no id (expected one of {_ID_KEYS}): {record!r}")
    name = str(lowered.get("name") or lowered.get("region_name") or region_id).strip()

    data: dict[str, float] = {}
    raw: dict[str, str] = {}
    for key, value in lowered.items():
        if value is None:
            continue
        raw[key] = str(value)
        number = parse_number(value)
        if number is not None:
            data[key] = number
    return Region(id=region_id, name=name, data=data, raw=raw)


def load_regions(path: str | Path) -> list[Region]:
    """Read regions from a UTF-8 CSV table or a JSON list/object."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"regions file not found: {path}. Create it or set REGIONS_FILE. "
            f"See data/regions.example.csv for the expected format."
        )
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            records = payload.get("regions")
            if records is None:
                records = [{"region_id": key, **value} for key, value in payload.items()]
        else:
            records = payload
        if not isinstance(records, list):
            raise ValueError("regions JSON must be a list or an object with a 'regions' list")
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f, delimiter=delimiter))
    else:
        raise ValueError(f"unsupported regions file format: {suffix} (use .csv or .json)")

    regions = [_normalise(record) for record in records]
    if not regions:
        raise ValueError(f"no regions found in {path}")
    seen: set[str] = set()
    for region in regions:
        if region.id in seen:
            raise ValueError(f"duplicate region id: {region.id}")
        seen.add(region.id)
    return regions


def validate_regions(regions: list[Region], required_indicators) -> list[str]:
    errors = []
    for region in regions:
        missing = [key for key in required_indicators if region.get(key) is None]
        if missing:
            errors.append(f"{region.id}: missing indicators {missing}")
    return errors


def region_profile(region: Region, indicators) -> str:
    return region.profile(indicators)
