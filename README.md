# INCA RAG

A small retrieval-augmented assistant for the ASPEKT swallowing protocol. Answers are generated only from indexed documents, carry citations, and are withheld when a check fails.

## Structure

```text
inca-rag/
├── README.md
├── docs/                           # paper (main.tex, SBC template, bibliography)
└── app/
    ├── docker-compose.yml          # pgvector database + API
    ├── .env.example                # copy to .env and set OPENROUTER_API_KEY
    ├── corpus/
    │   ├── base/                   # fixed corpus, indexed at startup
    │   └── extension/              # files uploaded through /ingest
    ├── db/initdb/init_pgvector.sql # enables pgvector; chunks table (vector(1024))
    ├── evaluation/
    │   ├── questions_synthetic.csv # 100 questions with expected answers and sources
    │   ├── evaluate.py             # evaluation pipeline
    │   └── output/                 # results.csv written by evaluate.py
    └── api/
        ├── Dockerfile
        ├── requirements.txt
        ├── src/rag/
        │   ├── config.py           # settings from environment variables
        │   ├── db.py               # database connection
        │   ├── llm.py              # embeddings (local) and chat (OpenRouter)
        │   ├── ingestion.py        # read, screen, chunk, embed, index
        │   ├── retrieval.py        # similarity search
        │   ├── chat.py             # answer pipeline
        │   ├── guardrails/
        │   │   ├── input.py        # prompt-injection block, PII anonymization
        │   │   ├── domain.py       # out-of-domain judge
        │   │   ├── output.py       # citation check
        │   │   └── groundedness.py # claim-support check
        │   ├── api/main.py         # HTTP endpoints
        │   └── static/index.html   # web UI: Chat, Upload, Corpus tabs
        └── tests/
```

## Setup

Requirements: Docker with Compose, and an [OpenRouter](https://openrouter.ai/) API key.

1. Copy `app/.env.example` to `app/.env` and set `OPENROUTER_API_KEY`.
2. Place the fixed corpus (`.pdf` or `.txt`) in `app/corpus/base/`.
3. From `app/`, run `docker compose up --build`.
4. Open http://localhost:8000.

The embedding model `BAAI/bge-m3` (about 2 GB) downloads on first start and is cached in the `hf_cache` volume.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness check. |
| GET | `/corpus` | Indexed files and chunk counts, grouped by folder. |
| POST | `/ingest` | Multipart upload of one `.pdf` or `.txt`; saved to `app/corpus/extension/` and indexed. |
| POST | `/chat` | Body `{"question": "..."}`; returns `{"answer", "sources", "withheld"}`. |

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://inca:inca@localhost:5432/inca` | Database connection. |
| `OPENROUTER_API_KEY` | none | Required for chat and the judges. |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter endpoint. |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Local sentence-transformers model. Changing it requires a new vector size. |
| `CHAT_MODEL` | `openai/gpt-4o-mini` | Model for answers and judges. |
| `CORPUS_DIR` | `corpus` | Folder indexed at startup. |
| `TOP_K` | `4` | Chunks retrieved per question. |
| `MIN_SIMILARITY` | `0.5` | Minimum similarity for a chunk to count. See Open issues. |
| `GROUNDEDNESS_THRESHOLD` | `0.8` | Share of answer claims that must be supported. |

## Request flow

1. Input filter: block prompt-injection patterns and anonymize CPF, email and phone numbers.
2. Domain judge: refuse questions outside swallowing physiology, VFSS rating and ASPEKT.
3. Retrieval: keep the top chunks whose similarity reaches `MIN_SIMILARITY`. If none, answer "not found".
4. Generation: the chat model answers from the retrieved excerpts and cites them as `[source]`.
5. Citation check: every line (paragraph or list item) of three or more words must cite a retrieved source.
6. Groundedness check: an LLM judge scores the share of claims supported by the excerpts.

Any failed check at steps 5 or 6 returns the withheld message, with no answer text, sources or excerpts.

## Corpus handling

- At startup, every `.pdf` and `.txt` under `app/corpus/` is indexed. Files are identified by relative path (`base/x.pdf`, `extension/y.txt`) and by SHA-256 hash.
- Unchanged files are skipped. Changed files are re-indexed. Deleted files have their chunks removed.
- Every document passes the input filter before indexing. Rejected documents are not indexed.
- Text is decoded as UTF-8, then Windows-1252, then Latin-1.

## Tests

From `app/api`, with `PYTHONPATH` set to `src`:

```powershell
cd app/api
$env:PYTHONPATH="src"; pytest tests
```

## Evaluation

`app/evaluation/questions_synthetic.csv` holds 100 questions: 60 in scope, with expected answers taken from the corpus, and 40 out of scope. `app/evaluation/evaluate.py` runs all of them through the real pipeline in a single pass. From `app/`:

```powershell
docker compose up -d --build
docker compose exec api python /eval/evaluate.py
```

The `/eval` path is inside the container, mounted from `app/evaluation/`.

It reports:

- **Pipeline outcomes:** routing accuracy, refusals, answered, withheld (by citation or groundedness) and not found.
- **Domain judge accuracy:** read from the same pass, with no extra LLM calls.
- **Answer match:** an LLM judge compares each answer with `expected_answer` as CORRECT, PARTIAL or WRONG. The judge is the same chat model, so treat these scores as indicative.
- **`MIN_SIMILARITY` calibration:** the threshold is chosen on a dev split and reported once on a held-out test split. Retrieval only.

Per-question results go to `app/evaluation/output/results.csv`, overwritten on each run.

## Open issues

- **Groundedness judge:** it is the same chat model that wrote the answer, so it can miss unsupported claims. Each claim adds one LLM call.
- **Out-of-domain judge:** its accuracy is unmeasured, and it adds one LLM call per question.
- **`MIN_SIMILARITY`:** `0.5` for BGE-M3. Checked on the synthetic question set, where the best dev threshold (0.502) matches it; recheck with real labels.
- **Evaluation:** Recall@k, MRR, faithfulness, safety rates, the labelled question set and the closed-book baseline are not implemented. See the paper's limitations.