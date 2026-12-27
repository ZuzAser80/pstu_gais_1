#!/usr/bin/env python3
"""FastAPI service exposing the sociological RAG coefficient pipeline."""

# Standard library
import asyncio
import json
import traceback
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http import HTTPStatus


# Runtime initialization
import runtime_bootstrap  # noqa: F401

# Third-party libraries
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


# Local application modules
from config import settings
from formula import FormulaSpec
from pipeline import RAGCoefficientEngine


engine: RAGCoefficientEngine | None = None
startup_error: str | None = None
_client: httpx.AsyncClient | None = None


def _get_http_client() -> httpx.AsyncClient:
    """Get or create the shared asynchronous HTTP client."""

    global _client
    client = _client
    if client is None:
        client = httpx.AsyncClient(
            base_url=settings.ollama_base_url,
            timeout=settings.ollama_timeout
        )
        _client = client
    return client


def _require_engine() -> RAGCoefficientEngine:
    """Return the initialized RAG engine or raise HTTP 503."""

    if engine is None:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail=startup_error or "Rag engine not available"
        )
    return engine


def _sse(event: str, data) -> str:
    """Format a Server-Sent Event."""

    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )


async def warm_up() -> None:
    """Warm up the Ollama connection."""

    try:
        client = _get_http_client()

        await client.post(
            "/api/generate",
            json={
                "model": settings.llm_model,
                "prompt": "ping",
                "stream": False,
            },
            timeout=30.0,
        )

    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown."""

    global engine, startup_error, _client

    # Reset application state before startup.
    engine = None
    startup_error = None

    try:
        # Initialize the RAG engine.
        try:
            engine = RAGCoefficientEngine(settings)

            print(
                f"RAG готов: {len(engine.chunks)} чанков, "
                f"{len(engine.regions)} регионов"
            )

        except Exception as exc:
            startup_error = f"{type(exc).__name__}: {exc}"

            traceback.print_exc()
            print(f"RAG недоступен: {startup_error}")

        # Warm up the Ollama connection.
        await warm_up()

        # Application starts accepting requests.
        yield

    finally:
        # Release the HTTP client.
        client = _client
        _client = None

        # Release the RAG engine.
        engine = None

        if client is not None:
            await client.aclose()


app = FastAPI(
    title="PSTU Socio Doc AI Service",
    lifespan=lifespan,
)


class CoefficientRequest(BaseModel):
    region_ids: list[str] | None = None
    stream: bool = False


class AskRequest(BaseModel):
    question: str
    top_k: int | None = None
    use_rag: bool = True


class GenerateRequest(BaseModel):
    prompt: str
    model: str = settings.llm_model
    language: str = "russian"
    use_rag: bool = True


async def _ollama_stream(prompt: str, model: str):
    client = _get_http_client()
    models_to_try = [model]
    if model != settings.llm_model:
        models_to_try.append(settings.llm_model)
    for attempt_model in models_to_try:
        try:
            async with client.stream(
                "POST", "/api/generate",
                json={"model": attempt_model, "prompt": prompt, "stream": True},
            ) as response:
                if response.status_code != 200:
                    if attempt_model == models_to_try[-1]:
                        yield _sse("error", {"error": f"Ollama returned {response.status_code}"})
                        yield _sse("done", [])
                    continue
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    event = "done" if data.get("done") else "token"
                    yield _sse(event, data)
                    if data.get("done"):
                        return
                return
        except httpx.HTTPError as exc:
            if attempt_model == models_to_try[-1]:
                yield _sse("error", {"error": str(exc)})
                yield _sse("done", [])


def _rag_context(question: str, top_k: int | None = None) -> tuple[str, list]:
    current = _require_engine()
    retriever = current.ask_retriever
    if top_k:
        docs = retriever.invoke(question)[:top_k]
    else:
        docs = retriever.invoke(question)
    context = "\n\n---\n\n".join(
        f"[{i}] {d.metadata.get('source', '')} | {d.metadata.get('section', '')}\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )
    return context, docs


@app.post("/api/coefficients")
async def coefficients(req: CoefficientRequest):
    current = _require_engine()
    if not req.stream:
        results = await asyncio.to_thread(current.compute, req.region_ids)
        return {
            "formula": current.spec.to_dict(),
            "warnings": current.data_warnings,
            "regions": [r.to_dict() for r in results],
        }

    async def event_stream():
        try:
            if current.data_warnings:
                yield _sse("warning", current.data_warnings)
            local_results = await asyncio.to_thread(current.compute, req.region_ids)
            for region in local_results:
                for name, coefficient in region.coefficients.items():
                    yield _sse("coefficient", {
                        "region_id": region.region_id, "name": name,
                        **coefficient.to_dict(),
                    })
                yield _sse("result", region.to_dict())
            yield _sse("done", [])
        except Exception as exc:
            yield _sse("error", {"error": str(exc)})
            yield _sse("done", [])

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    prompt = req.prompt
    if req.use_rag and engine is not None:
        context, _ = _rag_context(req.prompt)
        if context:
            prompt = (
                "Ответь строго по контексту из социологических статей. Если ответа нет — скажи, что не знаешь.\n\n"
                f"Контекст:\n{context}\n\nВопрос: {req.prompt}\nОтвет:"
            )
    return StreamingResponse(_ollama_stream(prompt, req.model), media_type="text/event-stream")


@app.post("/api/ask")
@app.post("/api/rag/ask")
async def ask(req: AskRequest):
    if not req.use_rag:
        return StreamingResponse(_ollama_stream(req.question, settings.llm_model), media_type="text/event-stream")
    context, docs = _rag_context(req.question, req.top_k)
    prompt = (
        "Ответь на вопрос строго по предоставленному контексту из социологических статей. "
        "Если ответа нет "
        "— скажи, что не знаешь.\n\n"
        f"Контекст:\n{context or 'Нет релевантных фрагментов.'}"
        f"\n\nВопрос: {req.question}\nОтвет:"
    )

    async def event_stream():
        async for chunk in _ollama_stream(prompt, settings.llm_model):
            yield chunk
        sources = [
            {"source": d.metadata.get("source", ""), "section": d.metadata.get("section", ""),
             "content": d.page_content[:500]}
            for d in docs
        ]
        yield _sse("sources", sources)
        yield _sse("done", [])

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/models")
async def models():
    client = _get_http_client()
    response = await client.get("/api/tags")
    response.raise_for_status()
    return [model["name"] for model in response.json().get("models", [])]


@app.get("/api/regions")
async def regions():
    current = _require_engine()
    return [region.to_dict() for region in current.regions]


@app.get("/api/formula")
async def formula():
    try:
        return FormulaSpec.from_file(settings.formula_file).to_dict()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/ingest")
async def ingest():
    current = _require_engine()
    await asyncio.to_thread(current.reindex)
    return {"status": "ok", "chunks": len(current.chunks)}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "rag_available": engine is not None,
        "startup_error": startup_error,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
