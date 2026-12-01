import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..chat import answer
from ..config import settings
from ..ingestion import corpus_summary, ingest_corpus, ingest_document, save_upload

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Index the corpus folder when the API starts."""
    for name, chunks in ingest_corpus(Path(settings.corpus_dir)).items():
        log.info("Indexed corpus file %s (%d chunks)", name, chunks)
    yield


app = FastAPI(title="INCA RAG", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(file: UploadFile) -> dict:
    """Save an uploaded .pdf or .txt to corpus/extension/ and index it."""
    data = await file.read()
    try:
        source, screened = await run_in_threadpool(save_upload, Path(settings.corpus_dir), file.filename or "", data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc) or "Only .pdf and .txt files are supported")
    chunks = await run_in_threadpool(ingest_document, source, data, screened)
    return {"file": source, "chunks": chunks}


@app.get("/corpus")
def corpus() -> dict:
    """Indexed files and chunk counts per group, for the Corpus tab."""
    return corpus_summary()


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    return answer(request.question)


# Mounted last so the API routes above take precedence over static files.
app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "static", html=True), name="static")
