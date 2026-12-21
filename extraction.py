#!/usr/bin/env python3
"""Structured coefficient extraction with evidence and reconciliation.

The LLM only extracts numbers and quotes that are present in (or directly
derived by a declared rule from) the retrieved articles.  All arithmetic,
aggregation and validation happen in Python.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from typing import Any

from formula import CoefficientSpec
from regions import parse_number

ARTICLE_PROMPT = """Ты — аналитик социологических публикаций. Извлеки численное значение коэффициента из предоставленных фрагментов статей.

Коэффициент: {name}
Описание: {description}
Единица измерения: {unit}
Данные региона: {profile}

Верни ТОЛЬКО валидный JSON следующего вида:
{{
  "value": число или null,
  "unit": "строка",
  "confidence": число от 0 до 1,
  "derivation": "краткое объяснение, откуда взято значение",
  "evidence": [
    {{"passage": номер фрагмента, "text": "дословная цитата из фрагмента"}}
  ]
}}

Правила:
- Используй только фрагменты ниже. Если явного значения нет — value: null, confidence: 0.
- Не выдумывай и не пересчитывай числа. Не используй внешние знания.
- Цитата должна быть дословной и подтверждать значение.

ФРАГМЕНТЫ:
{context}

ОТВЕТ (JSON):"""

REGIONAL_PROMPT = """Ты — аналитик социологических публикаций. Найди в статьях МЕТОДИКУ расчёта коэффициента по региональным индикаторам.

Коэффициент: {name}
Описание: {description}
Единица измерения: {unit}
Доступные индикаторы региона: {profile}

Верни ТОЛЬКО валидный JSON:
{{
  "value": null,
  "unit": "строка",
  "confidence": число от 0 до 1,
  "derivation": "описание найденного правила",
  "weights": {{"имя_индикатора": числовой вес}},
  "evidence": [
    {{"passage": номер фрагмента, "text": "дословная цитата с правилом"}}
  ]
}}

Правила:
- Веса должны быть указаны в статьях явно. Если правила нет — weights: {{}}, confidence: 0.
- Не выдумывай веса. Не используй значения из данных региона как веса.
- Цитата должна быть дословной.

ФРАГМЕНТЫ:
{context}

ОТВЕТ (JSON):"""


@dataclass
class EvidenceQuote:
    text: str
    source: str = ""
    article_id: str = ""
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None
    year: int | None = None
    sample_size: float | None = None
    passage: int | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "EvidenceQuote":
        return cls(
            text=str(data.get("text", "")),
            passage=int(data["passage"]) if data.get("passage") is not None else None,
            year=int(parse_number(data["year"])) if data.get("year") not in (None, "") else None,
            sample_size=parse_number(data.get("sample_size")),
        )

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "article_id": self.article_id,
            "section": self.section,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "year": self.year,
            "sample_size": self.sample_size,
        }


@dataclass
class CoefficientCandidate:
    value: float | None = None
    unit: str = ""
    confidence: float = 0.0
    derivation: str = ""
    evidence: list[EvidenceQuote] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)
    origin: str = "article"
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "value": self.value,
            "unit": self.unit,
            "confidence": round(self.confidence, 3),
            "derivation": self.derivation,
            "origin": self.origin,
            "weights": dict(self.weights),
            "evidence": [e.to_dict() for e in self.evidence],
            "error": self.error,
        }


@dataclass
class CoefficientResult:
    name: str
    value: float | None = None
    unit: str = ""
    confidence: float = 0.0
    derivation: str = ""
    status: str = "insufficient_evidence"
    evidence: list[EvidenceQuote] = field(default_factory=list)
    candidates: list[CoefficientCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "confidence": round(self.confidence, 3),
            "derivation": self.derivation,
            "status": self.status,
            "evidence": [e.to_dict() for e in self.evidence],
            "candidates": [c.to_dict() for c in self.candidates],
            "warnings": self.warnings,
        }


def parse_llm_json(text: str) -> dict:
    """Parse a JSON object from an LLM reply, tolerating code fences/noise."""
    if not isinstance(text, str):
        raise ValueError("LLM returned a non-string response")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```", 2)[1]
        if cleaned.lstrip().startswith("json"):
            cleaned = cleaned.lstrip()[4:]
        cleaned = cleaned.strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object found in LLM response: {text[:200]!r}")
    data = json.loads(cleaned[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON must be an object")
    return data


def candidate_from_dict(data: dict, origin: str = "article") -> CoefficientCandidate:
    value = parse_number(data.get("value"))
    confidence = parse_number(data.get("confidence"))
    confidence = min(1.0, max(0.0, confidence if confidence is not None else 0.0))
    weights = {}
    for key, raw_weight in (data.get("weights") or {}).items():
        weight = parse_number(raw_weight)
        if weight is not None:
            weights[str(key)] = weight
    evidence = [
        EvidenceQuote.from_dict(item)
        for item in (data.get("evidence") or [])
        if isinstance(item, dict)
    ]
    return CoefficientCandidate(
        value=value,
        unit=str(data.get("unit") or ""),
        confidence=confidence,
        derivation=str(data.get("derivation") or ""),
        evidence=evidence,
        weights=weights,
        origin=origin,
    )


def format_context(docs: list) -> str:
    blocks = []
    for index, doc in enumerate(docs, 1):
        meta = doc.metadata
        location = ""
        if meta.get("page_start") is not None:
            location = f", стр. {int(meta['page_start']) + 1}"
            if meta.get("page_end") not in (None, meta.get("page_start")):
                location += f"–{int(meta['page_end']) + 1}"
        header = f"[{index}] {meta.get('source', 'источник')} | {meta.get('section', '')}{location}"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def attach_evidence_sources(candidate: CoefficientCandidate, docs: list) -> None:
    """Fill citation metadata from retrieved chunks using evidence passage ids."""
    for quote in candidate.evidence:
        if quote.passage is None or not (1 <= quote.passage <= len(docs)):
            continue
        meta = docs[quote.passage - 1].metadata
        quote.source = quote.source or str(meta.get("source", ""))
        quote.article_id = quote.article_id or str(meta.get("article_id", ""))
        quote.section = quote.section or str(meta.get("section", ""))
        if quote.page_start is None and meta.get("page_start") is not None:
            quote.page_start = int(meta["page_start"])
        if quote.page_end is None and meta.get("page_end") is not None:
            quote.page_end = int(meta["page_end"])
        if quote.year is None:
            quote.year = int(parse_number(meta.get("year")) or 0) or None
        if quote.sample_size is None:
            quote.sample_size = parse_number(meta.get("sample_size"))


def compute_regional_value(weights: dict[str, float], region_data: dict[str, float]) -> tuple[float | None, str]:
    """Deterministically compute a weighted average from regional indicators."""
    pairs = []
    for name, weight in weights.items():
        value = region_data.get(name)
        if value is None or weight == 0:
            continue
        pairs.append((float(weight), float(value)))
    if not pairs:
        return None, "нет весов с данными по региону"
    denominator = sum(weight for weight, _ in pairs)
    if abs(denominator) < 1e-12:
        denominator = sum(abs(weight) for weight, _ in pairs)
    if abs(denominator) < 1e-12:
        return None, "сумма весов равна нулю"
    return sum(weight * value for weight, value in pairs) / denominator, ""


def reconcile(
    candidates: list[CoefficientCandidate],
    policy: str = "median",
    tolerance: float = 0.05,
) -> tuple[CoefficientCandidate | None, list[str], bool]:
    """Select/reconcile candidates, returning (chosen, warnings, conflict)."""
    usable = [c for c in candidates if c.value is not None]
    if not usable:
        return None, ["не найдено численных значений"], False

    warnings: list[str] = []
    values = [c.value for c in usable]
    conflict = len(values) > 1 and (max(values) - min(values)) > tolerance
    if conflict:
        warnings.append(
            f"расхождение значений {min(values):.4f}–{max(values):.4f} > {tolerance}"
        )

    if policy == "first":
        chosen = usable[0]
    elif policy == "latest":
        def year(candidate):
            years = [e.year or 0 for e in candidate.evidence]
            return max(years) if years else 0
        chosen = max(usable, key=year)
    elif policy == "highest_confidence":
        chosen = max(usable, key=lambda c: c.confidence)
    elif policy == "weighted":
        def weight(candidate):
            samples = [e.sample_size or 1 for e in candidate.evidence]
            return max(candidate.confidence, 0.01) * max(samples, default=1)
        chosen = max(usable, key=weight)
    else:
        aggregate = statistics.median(values) if policy == "median" else statistics.mean(values)
        chosen = CoefficientCandidate(
            value=float(aggregate),
            unit=next((c.unit for c in usable if c.unit), ""),
            confidence=sum(c.confidence for c in usable) / len(usable),
            derivation="; ".join(c.derivation for c in usable if c.derivation),
            evidence=[e for c in usable for e in c.evidence],
            origin="|".join(sorted({c.origin for c in usable})),
        )
    return chosen, warnings, conflict


def _call_llm(llm, prompt: str, docs: list, origin: str) -> tuple[CoefficientCandidate, str]:
    error = ""
    for attempt in range(2):
        try:
            response = llm.invoke(prompt)
            text = response if isinstance(response, str) else getattr(response, "content", str(response))
            candidate = candidate_from_dict(parse_llm_json(str(text)), origin=origin)
            attach_evidence_sources(candidate, docs)
            return candidate, ""
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                prompt = (
                    prompt
                    + "\n\nПРЕДЫДУЩИЙ ОТВЕТ НЕВАЛИДЕН. Верни строго один JSON-объект "
                      "по указанной схеме, без пояснений."
                )
    return CoefficientCandidate(origin=origin, error=error), error


def extract_coefficient(
    coef: CoefficientSpec,
    profile_text: str,
    retriever,
    llm,
    *,
    region_data: dict[str, float] | None = None,
    top_k: int = 8,
) -> CoefficientResult:
    """Retrieve evidence and produce one validated coefficient result."""
    query = " ".join(
        [coef.description, *coef.query_terms, "Данные региона:", profile_text]
    ).strip()
    docs = retriever.invoke(query)
    if top_k and len(docs) > top_k:
        docs = docs[:top_k]
    context = format_context(docs)
    template_values = {
        "name": coef.name,
        "description": coef.description,
        "unit": coef.unit or "не указана",
        "profile": profile_text,
        "context": context or "Нет релевантных фрагментов.",
    }
    candidates: list[CoefficientCandidate] = []

    if coef.source in {"article", "both"}:
        prompt = ARTICLE_PROMPT.format(**template_values)
        candidate, error = _call_llm(llm, prompt, docs, origin="article")
        candidates.append(candidate)
    if coef.source in {"regional", "both"}:
        prompt = REGIONAL_PROMPT.format(**template_values)
        candidate, error = _call_llm(llm, prompt, docs, origin="regional")
        if candidate.weights:
            data = region_data if region_data is not None else _region_data(profile_text)
            value, calc_error = compute_regional_value(candidate.weights, data)
            candidate.value = value
            if calc_error:
                candidate.error = calc_error
        candidates.append(candidate)

    chosen, warnings, conflict = reconcile(candidates, coef.aggregation, coef.tolerance)
    result = CoefficientResult(name=coef.name, candidates=candidates, warnings=warnings)
    if chosen is None:
        result.warnings.append("недостаточно доказательств для значения коэффициента")
        return result

    result.value = chosen.value
    result.unit = chosen.unit or coef.unit
    result.confidence = chosen.confidence
    result.derivation = chosen.derivation
    result.evidence = chosen.evidence
    result.status = "ok" if chosen.value is not None else "insufficient_evidence"
    if chosen.error:
        result.warnings.append(chosen.error)
    if conflict:
        result.warnings.append(" Значение усреднено по расходящимся источникам — проверьте вручную.")
    if coef.evidence_required and not result.evidence:
        result.warnings.append("нет цитат-подтверждений")
        result.status = "insufficient_evidence"
    return result


def _region_data(profile_text: str) -> dict[str, float]:
    """Recover indicator values from the profile string built by Region.profile."""
    data: dict[str, float] = {}
    for part in profile_text.split("|")[1:]:
        if "=" not in part:
            continue
        key, raw = part.split("=", 1)
        value = parse_number(raw)
        if value is not None:
            data[key.strip()] = value
    return data
