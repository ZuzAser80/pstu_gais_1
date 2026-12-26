# PSTU Socio Doc AI

A local RAG pipeline for sociological journal articles. It indexes PDF/TXT
articles, extracts coefficients for a user-defined formula **per region**, and
returns every value together with verbatim evidence and source pages. The LLM
never performs arithmetic and never invents values: extraction is structured,
aggregation and formula evaluation are deterministic Python, and missing
evidence produces `insufficient_evidence` instead of a guess.

Stack: Ollama (`mistral`) + `intfloat/multilingual-e5-small` embeddings +
Chroma + BM25 hybrid retrieval (reciprocal-rank fusion) + FastAPI.

## Setup

```bash
pip install -r requirements.txt
ollama pull mistral
mkdir -p corpus data
cp data/regions.example.csv data/regions.csv   # then edit with real data
# put sociological articles (PDF/TXT) into corpus/
# replace config/formula.json with the real formula spec
python main.py index
python main.py coefficients --json result.json
```

Optional article metadata goes into `data/articles.csv` (see below). The index
is built on first use and reused afterwards; `POST /api/ingest` or
`python main.py reindex` rebuilds it.

## Formula specification (`config/formula.json`)

```json
{
  "name": "Индекс благополучия",
  "description": "Что вычисляет формула",
  "expression": "k_trust*trust_index + k_education*education_index",
  "output_unit": "условные единицы",
  "inputs": ["trust_index", "education_index"],
  "coefficients": {
    "k_trust": {
      "description": "Что означает коэффициент",
      "source": "article",
      "unit": "доля",
      "min": 0, "max": 1,
      "sign": "nonnegative",
      "indicators": ["trust_index"],
      "query_terms": ["социальное доверие", "social trust"],
      "aggregation": "median",
      "evidence_required": true,
      "tolerance": 0.05
    }
  },
  "constraints": [
    {"type": "sum_to", "coefficients": ["k_trust", "k_education"], "value": 1, "tolerance": 0.02},
    {"type": "order", "left": "k_trust", "operator": ">=", "right": "k_education"}
  ]
}
```

- `expression` supports `+ - * / ** %`, parentheses, numbers, coefficient names
  and names from `inputs`. Calls/attributes/comprehensions are rejected (the
  expression is evaluated with a safe AST walker, never `eval`).
- `source`:
  - `article` — the LLM extracts an explicitly reported value from passages.
  - `regional` — the LLM finds a *rule* from the literature: a JSON `weights`
    map `{indicator: weight}`. The coefficient value is then computed in Python
    as a weighted average of that region's indicator values.
  - `both` — try the explicit value first, fall back to the regional rule,
    then reconcile candidates.
- `aggregation`: `median`, `mean`, `first`, `latest` (newest cited year),
  `highest_confidence`, `weighted` (confidence × sample size). Disagreements
  larger than `tolerance` raise a warning.
- `sign`: `any`, `positive`, `negative`, `nonnegative`, `nonpositive`; `min`/`max`
  and `constraints` are checked before the formula is evaluated.
- Keys beginning with `_` (e.g. `_note`) are ignored.

## Regional data (`data/regions.csv` or `.json`)

CSV must have an id column (`region_id`, `id`, `region` or `name`) and one column
per indicator named in the spec's `inputs` and `coefficients[].indicators`.
Comma decimals and `%` are accepted; store percentages as fractions (`0.35`).
JSON can be a list of objects or `{"regions": [...]}`. Missing indicators are
reported as warnings and the dependent coefficient cannot be computed.

## Article manifest (`data/articles.csv`, optional)

Columns: `file,article_id,title,journal,year,doi,authors,sample_size,regions,indicators`.
`file` is the path relative to `corpus/`. Unspecified fields default to empty
values. `regions`/`indicators` are comma-separated strings used only as
metadata (not yet as retrieval filters; see `METADATA_FILTER`).

## Configuration

All settings can be overridden by environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CORPUS_DIR` | `./corpus` | Articles directory |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Index directory |
| `ARTICLE_MANIFEST` | `./data/articles.csv` | Article metadata CSV |
| `REGIONS_FILE` | `./data/regions.csv` | Regional data |
| `FORMULA_SPEC_FILE` | `./config/formula.json` | Formula spec |
| `EMBEDDING_MODEL_NAME` | `intfloat/multilingual-e5-small` | Embedding model |
| `LLM_MODEL_NAME` | `mistral` | Ollama model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `EVIDENCE_K` | `8` | Passages shown to the extractor |
| `TOP_K` | `4` | Passages for ad-hoc questions |
| `METADATA_FILTER` | unset | JSON dict passed to Chroma `where` (e.g. `{"year": 2023}`) |
| `SECTION_KEYWORDS` | built-in list | Comma-separated extra section-heading keywords |

## CLI

```bash
python main.py index                        # rebuild vector index
python main.py coefficients --region msk    # one region
python main.py coefficients --json out.json # all regions, structured output
python main.py ask "Как оценивается доверие?"
python main.py                              # interactive mode
```

## HTTP API (`uvicorn api:app --port 8001`)

- `POST /api/coefficients` — body `{"region_ids": ["msk"], "stream": false}`.
  Returns per-coefficient values, confidence, evidence, warnings and the
  computed formula value. With `"stream": true`, SSE events `coefficient`,
  `result`, `done` are emitted (and `error` on failure).
- `POST /api/ask` (alias `/api/rag/ask`) — SSE `token`, `sources`, `done`.
- `POST /api/generate` — RAG-augmented direct Ollama generation, SSE stream.
- `GET /api/regions`, `GET /api/formula`, `GET /api/models`, `GET /health`.
- `POST /api/ingest` — rebuild the index from the corpus.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

The tests cover formula parsing/evaluation, regional data loading, section
splitting and evidence reconciliation. They do not require Ollama, Chroma or
the article corpus.

## Known limitations

- RAG does not fine-tune model weights; the articles are indexed, so new
  articles only require reindexing, not retraining.
- Metadata filters use exact equality (or `$in` for list values), so region
  tags are stored as strings; use query text for region-specific retrieval.
- Extraction quality depends on whether articles state values/rules explicitly;
  ambiguous or implicit numbers should be reviewed manually using the returned
  citations.
