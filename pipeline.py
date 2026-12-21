#!/usr/bin/env python3
"""Orchestration: load spec/regions/index and compute coefficients per region."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field

from langchain_community.llms import Ollama

from config import Settings, settings as default_settings
from extraction import CoefficientResult, extract_coefficient
from formula import FormulaSpec
from index import ensure_index, get_retriever
from regions import Region, load_regions, region_profile, validate_regions


@dataclass
class RegionResult:
    region_id: str
    region_name: str
    coefficients: dict[str, CoefficientResult] = field(default_factory=dict)
    inputs: dict[str, float] = field(default_factory=dict)
    formula_value: float | None = None
    formula_error: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "region_id": self.region_id,
            "region_name": self.region_name,
            "inputs": self.inputs,
            "coefficients": {name: result.to_dict() for name, result in self.coefficients.items()},
            "formula_value": self.formula_value,
            "formula_error": self.formula_error,
            "warnings": self.warnings,
        }


class RAGCoefficientEngine:
    """End-to-end engine used by both the CLI and the HTTP API."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        spec: FormulaSpec | None = None,
        regions: list[Region] | None = None,
    ):
        self.settings = settings or default_settings
        self.spec = spec or FormulaSpec.from_file(self.settings.formula_file)
        self.data_warnings: list[str] = []
        if regions is not None:
            self.regions = regions
        else:
            try:
                self.regions = load_regions(self.settings.regions_file)
            except FileNotFoundError as exc:
                self.regions = []
                self.data_warnings.append(str(exc))
        self.data_warnings.extend(validate_regions(self.regions, self.spec.required_indicators()))
        self.vectordb, self.chunks = ensure_index(self.settings)
        self.retriever = get_retriever(
            self.vectordb, self.chunks, self.settings, top_k=self.settings.evidence_k
        )
        self.ask_retriever = get_retriever(
            self.vectordb, self.chunks, self.settings, top_k=self.settings.top_k
        )
        self.llm = self._make_llm()

    def _make_llm(self):
        kwargs = dict(
            model=self.settings.llm_model,
            temperature=self.settings.temperature,
            num_gpu=self.settings.num_gpu,
            num_thread=self.settings.num_thread,
        )
        try:
            return Ollama(base_url=self.settings.ollama_base_url, **kwargs)
        except TypeError:
            return Ollama(**kwargs)

    def reindex(self) -> None:
        """Rebuild the vector index and both retrievers from the corpus."""
        from index import build_index

        if self.settings.index_dir and os.path.exists(self.settings.index_dir):
            shutil.rmtree(self.settings.index_dir)
        self.vectordb, self.chunks = build_index(
            self.settings.corpus_dir, self.settings.index_dir, self.settings
        )
        if not self.vectordb or not self.chunks:
            raise RuntimeError("corpus is empty; nothing to index")
        self.retriever = get_retriever(
            self.vectordb, self.chunks, self.settings, top_k=self.settings.evidence_k
        )
        self.ask_retriever = get_retriever(
            self.vectordb, self.chunks, self.settings, top_k=self.settings.top_k
        )

    def ask_context(self, question: str) -> list:
        return self.ask_retriever.invoke(question)

    def compute(self, region_ids: list[str] | None = None) -> list[RegionResult]:
        """Compute coefficients and the formula value for the requested regions."""
        if region_ids:
            wanted = set(region_ids)
            selected = [
                region for region in self.regions
                if region.id in wanted or region.name in wanted
            ]
            unknown = wanted - {r.id for r in selected} - {r.name for r in selected}
            if unknown:
                raise ValueError(f"unknown region ids: {sorted(unknown)}")
        else:
            selected = list(self.regions)

        results = []
        for region in selected:
            result = RegionResult(region_id=region.id, region_name=region.name)
            result.warnings.extend(
                warning for warning in self.data_warnings
                if warning.startswith(f"{region.id}:")
            )
            inputs: dict[str, float] = {}
            for name in self.spec.inputs:
                value = region.get(name)
                if value is None:
                    result.warnings.append(f"{region.id}: нет входного индикатора '{name}'")
                else:
                    inputs[name] = value
            result.inputs = inputs

            for name, coef in self.spec.coefficients.items():
                indicators = coef.indicators or tuple(self.spec.inputs)
                profile = region_profile(region, indicators)
                coefficient = extract_coefficient(
                    coef, profile, self.retriever, self.llm,
                    region_data=region.data,
                    top_k=self.settings.evidence_k,
                )
                if coefficient.value is not None:
                    errors = self.spec.check_values({name: coefficient.value})
                    if errors:
                        coefficient.status = "invalid"
                        coefficient.warnings.extend(errors)
                result.coefficients[name] = coefficient

            values = {
                name: coefficient.value for name, coefficient in result.coefficients.items()
            }
            constraint_errors = self.spec.check_values(values)
            for error in constraint_errors:
                result.warnings.append(error)

            missing = [name for name, value in values.items() if value is None]
            if missing:
                result.formula_error = f"не получены коэффициенты: {', '.join(missing)}"
            else:
                try:
                    result.formula_value = self.spec.evaluate({**inputs, **values})
                except ValueError as exc:
                    result.formula_error = str(exc)
            results.append(result)
        return results
