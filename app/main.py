"""RAG Knowledge Assistant — FastAPI application.

Hybrid retrieval (vector + BM25) over a Chroma vector store, with a pluggable
LLM provider. Falls back to extractive answering so the demo works without
an API key.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.ingest import EXTENSIONS, Ingester
from app.rag import RAGEngine

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    status: Literal["answered", "uncited", "not_covered"]
    citations: list[dict]
    sources: list[dict]
    retrieval_time_ms: float
    provider: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store_path = os.getenv("STORE_PATH", "./chroma_db")
    app.state.data_dir = Path(os.getenv("DATA_DIR", "./data")).resolve()
    app.state.ingester = Ingester(app.state.store_path)
    if app.state.ingester.count() == 0:
        # A first start answers questions straight away, including in Docker.
        app.state.ingester.ingest_path(str(app.state.data_dir))
    app.state.rag = RAGEngine(
        store_path=app.state.store_path,
        llm_api_key=os.getenv("OPENAI_API_KEY"),
        llm_base_url=os.getenv("LLM_BASE_URL"),
        llm_model=os.getenv("LLM_MODEL"),
    )
    yield
    app.state.rag.close()


app = FastAPI(title="RAG Knowledge Assistant", version="1.0.0", lifespan=lifespan)


@app.get("/")
def root():
    return {"status": "ok", "service": "rag-knowledge-assistant"}


@app.get("/health")
def health():
    return {"status": "ok", "service": "rag-knowledge-assistant"}


@app.get("/stats")
def stats():
    return app.state.ingester.stats()


def _inside_data_dir(path: str) -> Path:
    """Resolve a requested path, and refuse anything outside ``DATA_DIR``."""
    data_dir = app.state.data_dir
    target = Path(path).resolve()
    if not target.is_relative_to(data_dir):
        raise HTTPException(status_code=403, detail="Path is outside the data folder")
    if not target.exists():
        raise HTTPException(status_code=404, detail="Path not found")
    if target.is_file():
        files = [target] if target.suffix in EXTENSIONS else []
    else:
        files = [f for f in target.rglob("*") if f.suffix in EXTENSIONS]
    if not files:
        raise HTTPException(status_code=400, detail="No .txt, .md or .pdf files there")
    # A link inside the folder can still point out of it.
    if not all(f.resolve().is_relative_to(data_dir) for f in files):
        raise HTTPException(status_code=403, detail="Path is outside the data folder")
    return target


@app.post("/ingest")
def ingest(path: str):
    count = app.state.ingester.ingest_path(str(_inside_data_dir(path)))
    return {"chunks_ingested": count, "total_chunks": app.state.ingester.count()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        result = app.state.rag.answer(req.query, k=req.k)
    except Exception as e:  # noqa: BLE001
        logger.exception("Answering failed")
        raise HTTPException(status_code=500, detail="Could not answer the question") from e
    return AskResponse(**result)
