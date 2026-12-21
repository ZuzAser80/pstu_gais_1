#!/usr/bin/env python3
"""Declarative formula specification, validation and safe evaluation.

The specification is a JSON file (see config/formula.json for an example).  It
defines the formula expression, the coefficients that must be produced, the
regional inputs they depend on, and the constraints every result must satisfy.
No library beyond the standard library is used here on purpose: the spec can be
validated and evaluated without a running Ollama or vector database.
"""
from __future__ import annotations

import ast
import json
import operator
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_ALLOWED_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SOURCES = {"article", "regional", "both"}
_AGGREGATIONS = {"median", "mean", "latest", "highest_confidence", "first", "weighted"}
_SIGNS = {"any", "positive", "negative", "nonnegative", "nonpositive"}


def _clean(data: dict) -> dict:
    """Drop private keys such as ``_note`` used for in-file documentation."""
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _as_float(value: Any, label: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number, got {value!r}") from exc


@dataclass(frozen=True)
class CoefficientSpec:
    """One coefficient the pipeline must produce for every region."""

    name: str
    description: str = ""
    source: str = "article"          # article | regional | both
    unit: str = ""
    min: float | None = None
    max: float | None = None
    sign: str = "any"
    indicators: tuple[str, ...] = ()
    query_terms: tuple[str, ...] = ()
    aggregation: str = "median"
    evidence_required: bool = True
    tolerance: float = 0.05

    @classmethod
    def from_dict(cls, name: str, data: dict) -> "CoefficientSpec":
        data = _clean(data)
        unknown = set(data) - {
            "description", "source", "unit", "min", "max", "sign", "indicators",
            "query_terms", "aggregation", "evidence_required", "tolerance",
        }
        if unknown:
            raise ValueError(f"coefficient '{name}': unknown fields {sorted(unknown)}")
        source = str(data.get("source", "article")).lower()
        if source not in _SOURCES:
            raise ValueError(f"coefficient '{name}': source must be one of {sorted(_SOURCES)}")
        aggregation = str(data.get("aggregation", "median")).lower()
        if aggregation not in _AGGREGATIONS:
            raise ValueError(f"coefficient '{name}': aggregation must be one of {sorted(_AGGREGATIONS)}")
        sign = str(data.get("sign", "any")).lower()
        if sign not in _SIGNS:
            raise ValueError(f"coefficient '{name}': sign must be one of {sorted(_SIGNS)}")
        return cls(
            name=name,
            description=str(data.get("description", "")),
            source=source,
            unit=str(data.get("unit", "")),
            min=_as_float(data["min"], f"{name}.min") if data.get("min") is not None else None,
            max=_as_float(data["max"], f"{name}.max") if data.get("max") is not None else None,
            sign=sign,
            indicators=tuple(str(x) for x in data.get("indicators", [])),
            query_terms=tuple(str(x) for x in data.get("query_terms", [])),
            aggregation=aggregation,
            evidence_required=bool(data.get("evidence_required", True)),
            tolerance=_as_float(data.get("tolerance", 0.05), f"{name}.tolerance"),
        )

    def to_dict(self) -> dict:
        return {
            "description": self.description,
            "source": self.source,
            "unit": self.unit,
            "min": self.min,
            "max": self.max,
            "sign": self.sign,
            "indicators": list(self.indicators),
            "query_terms": list(self.query_terms),
            "aggregation": self.aggregation,
            "evidence_required": self.evidence_required,
            "tolerance": self.tolerance,
        }

    def validate(self) -> list[str]:
        errors = []
        if not self.name.strip():
            errors.append("coefficient name is empty")
        if self.min is not None and self.max is not None and self.min > self.max:
            errors.append(f"coefficient '{self.name}': min > max")
        if self.source in {"regional", "both"} and not self.indicators:
            errors.append(f"coefficient '{self.name}': source '{self.source}' requires indicators")
        return errors


@dataclass
class FormulaSpec:
    """Parsed and validated formula specification."""

    name: str
    expression: str
    coefficients: dict[str, CoefficientSpec] = field(default_factory=dict)
    inputs: tuple[str, ...] = ()
    constraints: tuple[dict, ...] = ()
    output_unit: str = ""
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "FormulaSpec":
        data = _clean(data)
        unknown = set(data) - {
            "name", "expression", "coefficients", "inputs", "constraints",
            "output_unit", "description",
        }
        if unknown:
            raise ValueError(f"formula spec: unknown fields {sorted(unknown)}")
        coefficients_data = data.get("coefficients")
        if not isinstance(coefficients_data, dict) or not coefficients_data:
            raise ValueError("formula spec: 'coefficients' must be a non-empty object")
        coefficients = {
            name: CoefficientSpec.from_dict(name, spec)
            for name, spec in coefficients_data.items()
        }
        spec = cls(
            name=str(data.get("name", "unnamed")),
            expression=str(data.get("expression", "")),
            coefficients=coefficients,
            inputs=tuple(str(x) for x in data.get("inputs", [])),
            constraints=tuple(_clean(c) for c in data.get("constraints", [])),
            output_unit=str(data.get("output_unit", "")),
            description=str(data.get("description", "")),
        )
        errors = spec.validate()
        if errors:
            raise ValueError("invalid formula spec:\n  - " + "\n  - ".join(errors))
        return spec

    @classmethod
    def from_file(cls, path: str | Path) -> "FormulaSpec":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "expression": self.expression,
            "output_unit": self.output_unit,
            "inputs": list(self.inputs),
            "coefficients": {k: v.to_dict() for k, v in self.coefficients.items()},
            "constraints": [dict(c) for c in self.constraints],
        }

    def coefficient_names(self) -> tuple[str, ...]:
        return tuple(self.coefficients)

    def required_indicators(self) -> set[str]:
        result = set(self.inputs)
        for coef in self.coefficients.values():
            result.update(coef.indicators)
        return result

    def validate(self) -> list[str]:
        errors: list[str] = []
        for coef in self.coefficients.values():
            errors.extend(coef.validate())
        if not self.expression.strip():
            errors.append("expression is empty")

        allowed_names = set(self.coefficients) | set(self.inputs)
        try:
            tree = ast.parse(self.expression, mode="eval")
        except SyntaxError as exc:
            return errors + [f"expression syntax error: {exc}"]

        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id not in allowed_names:
                errors.append(f"expression references unknown variable '{node.id}'")
            if isinstance(node, (ast.Call, ast.Attribute, ast.Subscript, ast.Lambda, ast.ListComp)):
                errors.append(f"expression contains unsupported construct: {type(node).__name__}")

        for constraint in self.constraints:
            ctype = constraint.get("type")
            if ctype == "sum_to":
                names = constraint.get("coefficients", [])
                if not isinstance(names, list) or not names:
                    errors.append("sum_to constraint requires a coefficient list")
                for name in names or []:
                    if name not in self.coefficients:
                        errors.append(f"sum_to constraint references unknown coefficient '{name}'")
                _as_float(constraint.get("value", 0), "sum_to.value")
            elif ctype == "order":
                for side in ("left", "right"):
                    if constraint.get(side) not in self.coefficients:
                        errors.append(f"order constraint references unknown coefficient '{constraint.get(side)}'")
                if constraint.get("operator") not in {">", ">=", "<", "<=", "=="}:
                    errors.append("order constraint has invalid operator")
            else:
                errors.append(f"unknown constraint type: {ctype!r}")
        return errors

    def check_values(self, values: dict[str, float | None]) -> list[str]:
        """Validate coefficient values against ranges, signs and constraints."""
        errors: list[str] = []
        for name, coef in self.coefficients.items():
            value = values.get(name)
            if value is None:
                continue
            value = _as_float(value, name)
            if coef.min is not None and value < coef.min:
                errors.append(f"{name}={value} below min {coef.min}")
            if coef.max is not None and value > coef.max:
                errors.append(f"{name}={value} above max {coef.max}")
            if coef.sign == "positive" and value <= 0:
                errors.append(f"{name}={value} must be positive")
            if coef.sign == "negative" and value >= 0:
                errors.append(f"{name}={value} must be negative")
            if coef.sign == "nonnegative" and value < 0:
                errors.append(f"{name}={value} must be non-negative")
            if coef.sign == "nonpositive" and value > 0:
                errors.append(f"{name}={value} must be non-positive")

        for constraint in self.constraints:
            ctype = constraint.get("type")
            if ctype == "sum_to":
                names = constraint.get("coefficients", [])
                if any(values.get(name) is None for name in names):
                    continue
                total = sum(float(values[name]) for name in names)
                expected = float(constraint.get("value", 0))
                tolerance = float(constraint.get("tolerance", 0.01))
                if abs(total - expected) > tolerance:
                    errors.append(
                        f"sum({', '.join(names)})={total:.4f}, expected {expected} ±{tolerance}"
                    )
            elif ctype == "order":
                left, right = values.get(constraint.get("left")), values.get(constraint.get("right"))
                if left is None or right is None:
                    continue
                op = {
                    ">": operator.gt, ">=": operator.ge, "<": operator.lt,
                    "<=": operator.le, "==": operator.eq,
                }[constraint["operator"]]
                if not op(float(left), float(right)):
                    errors.append(
                        f"{constraint['left']} {constraint['operator']} {constraint['right']} violated"
                    )
        return errors

    def evaluate(self, values: dict[str, float]) -> float:
        """Evaluate the expression with a safe AST walker (no eval/exec)."""
        tree = ast.parse(self.expression, mode="eval")

        def walk(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return walk(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.Name):
                if node.id not in values or values[node.id] is None:
                    raise ValueError(f"missing value for '{node.id}'")
                return _as_float(values[node.id], node.id)
            if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
                left, right = walk(node.left), walk(node.right)
                try:
                    return _ALLOWED_BINOPS[type(node.op)](left, right)
                except ZeroDivisionError as exc:
                    raise ValueError("division by zero in formula") from exc
            if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
                return _ALLOWED_UNARYOPS[type(node.op)](walk(node.operand))
            raise ValueError(f"unsupported expression element: {type(node).__name__}")

        return float(walk(tree))
