#!/usr/bin/env python3
"""CLI for the sociological-article RAG coefficient pipeline.

Examples:
    python main.py index
    python main.py coefficients --region msk
    python main.py coefficients --json out.json
    python main.py ask "Как оценивается социальное доверие?"
    python main.py                      # interactive mode
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("CHROMA_TELEMETRY", "false")
os.environ.setdefault("NO_CHROMA_TELEMETRY", "true")
os.environ.setdefault("POSTHOG_DISABLED", "1")

if sys.stdin.encoding and sys.stdin.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdin.reconfigure(encoding="utf-8")
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import Settings
from embeddings import E5Embeddings  # noqa: F401 - kept importable for compatibility
from index import build_index
from pipeline import RAGCoefficientEngine


def _settings(args: argparse.Namespace) -> Settings:
    overrides = {
        "CORPUS_DIR": args.corpus,
        "CHROMA_PERSIST_DIR": args.index,
        "FORMULA_SPEC_FILE": args.spec,
        "REGIONS_FILE": args.regions,
        "ARTICLE_MANIFEST": args.manifest,
    }
    for key, value in overrides.items():
        if value:
            os.environ[key] = value
    return Settings.from_env()


def _print_results(results) -> None:
    for region in results:
        print(f"\n=== {region.region_name} (id={region.region_id}) ===")
        for name, coefficient in region.coefficients.items():
            unit = f" {coefficient.unit}" if coefficient.unit else ""
            value = coefficient.value if coefficient.value is not None else "—"
            print(f"  {name}: {value}{unit} [{coefficient.status}]")
            for quote in coefficient.evidence[:2]:
                location = ""
                if quote.page_start is not None:
                    location = f", стр. {quote.page_start + 1}"
                print(f"      • {quote.source}{location}: {quote.text[:140]}")
            for warning in coefficient.warnings:
                print(f"      ! {warning}")
        if region.formula_value is not None:
            print(f"  Формула: {region.formula_value:.4f}")
        elif region.formula_error:
            print(f"  Формула: недоступна ({region.formula_error})")
        for warning in region.warnings:
            print(f"  ! {warning}")
    print()


def cmd_index(args, settings: Settings) -> None:
    vectordb, chunks = build_index(
        settings.corpus_dir, settings.index_dir, settings, settings.manifest_file
    )
    if not vectordb:
        print("Индекс не создан: нет статей.")
        sys.exit(1)
    print(f"Готово: {len(chunks)} чанков.")


def cmd_coefficients(args, settings: Settings, engine: RAGCoefficientEngine | None = None) -> None:
    engine = engine or RAGCoefficientEngine(settings)
    for warning in engine.data_warnings:
        print(f"! {warning}")
    results = engine.compute(args.region)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"regions": [r.to_dict() for r in results]}, f, ensure_ascii=False, indent=2)
        print(f"Результат записан в {args.json}")
    else:
        _print_results(results)


def cmd_ask(args, settings: Settings, engine: RAGCoefficientEngine | None = None) -> None:
    engine = engine or RAGCoefficientEngine(settings)
    docs = engine.ask_context(args.question)
    context = "\n\n---\n\n".join(
        f"[{i}] {d.metadata.get('source', '')} | {d.metadata.get('section', '')}\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )
    prompt = (
        "Ответь на вопрос строго по контексту из социологических статей. "
        "Если ответа нет — скажи, что не знаешь.\n\n"
        f"Контекст:\n{context or 'Нет релевантных фрагментов.'}\n\nВопрос: {args.question}\nОтвет:"
    )
    response = engine.llm.invoke(prompt)
    text = response if isinstance(response, str) else getattr(response, "content", str(response))
    print(text)
    print("\nИсточники:")
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page_start")
        suffix = f", стр. {int(page) + 1}" if page is not None else ""
        print(f"  {i}. {doc.metadata.get('source', 'неизвестный')}{suffix}")


def interactive(settings: Settings) -> None:
    engine = None
    print("=== Социологический RAG ===")
    print(f"Формула:      {settings.formula_file}")
    print(f"Регионы:      {settings.regions_file}")
    print(f"Корпус:       {settings.corpus_dir}")
    print("Команды: coefficients [id], ask <вопрос>, reindex, regions, exit\n")

    while True:
        try:
            command = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not command:
            continue
        if command.lower() in {"exit", "quit"}:
            break
        if command.lower() == "reindex":
            try:
                if engine is None:
                    engine = RAGCoefficientEngine(settings)
                engine.reindex()
                print("Индекс пересоздан.")
            except Exception as exc:
                print(f"Ошибка: {exc}")
            continue
        if command.lower() == "regions":
            try:
                from regions import load_regions
                for region in load_regions(settings.regions_file):
                    print(f"  {region.id}: {region.name}")
            except Exception as exc:
                print(f"Ошибка: {exc}")
            continue
        if command.lower() == "formula":
            try:
                from formula import FormulaSpec
                spec = FormulaSpec.from_file(settings.formula_file)
                print(spec.expression)
                print(f"Коэффициенты: {', '.join(spec.coefficient_names())}")
            except Exception as exc:
                print(f"Ошибка: {exc}")
            continue

        try:
            if engine is None:
                engine = RAGCoefficientEngine(settings)
            if command.lower().startswith("ask "):
                args = argparse.Namespace(question=command[4:].strip())
                cmd_ask(args, settings, engine)
            else:
                region = None
                if command.lower().startswith("coef"):
                    region = command.split(maxsplit=1)[1:] or None
                args = argparse.Namespace(region=region, json=None)
                cmd_coefficients(args, settings, engine)
        except Exception as exc:
            print(f"Ошибка: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", help="папка со статьями (CORPUS_DIR)")
    parser.add_argument("--index", help="папка векторного индекса (CHROMA_PERSIST_DIR)")
    parser.add_argument("--spec", help="JSON со спецификацией формулы (FORMULA_SPEC_FILE)")
    parser.add_argument("--regions", help="CSV/JSON с данными регионов (REGIONS_FILE)")
    parser.add_argument("--manifest", help="CSV с метаданными статей (ARTICLE_MANIFEST)")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("index", help="построить векторный индекс заново")

    coef = sub.add_parser("coefficients", help="посчитать коэффициенты по регионам")
    coef.add_argument("--region", nargs="+", help="id или названия регионов")
    coef.add_argument("--json", help="записать результат в JSON-файл")

    ask = sub.add_parser("ask", help="задать вопрос по корпусу статей")
    ask.add_argument("question")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    settings = _settings(args)
    if args.command == "index":
        cmd_index(args, settings)
    elif args.command == "coefficients":
        cmd_coefficients(args, settings)
    elif args.command == "ask":
        cmd_ask(args, settings)
    else:
        interactive(settings)


if __name__ == "__main__":
    main()
