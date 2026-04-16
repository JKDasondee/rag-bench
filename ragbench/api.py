from __future__ import annotations
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .config import settings
from .pipeline import build_retriever, build_reranker, ingest_dir, answer_query
from .providers import get_provider

app = FastAPI(title="rag-bench", version="0.1.0")


class AskRequest(BaseModel):
    question: str
    retriever: str = "hybrid"
    reranker: str = "none"
    provider: str = "openai"
    model: str | None = None
    top_k: int = 10
    rerank_top_k: int = 5


@lru_cache(maxsize=8)
def _cached_retriever(kind: str):
    r = build_retriever(kind)
    chunks = ingest_dir(settings.ragbench_data_dir)
    if not chunks:
        raise RuntimeError("empty corpus")
    r.index(chunks)
    return r


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    try:
        r = _cached_retriever(req.retriever)
        rr = build_reranker(req.reranker)
        p = get_provider(req.provider)
        ans = answer_query(req.question, r, rr, p, req.model, req.top_k, req.rerank_top_k)
        return ans.model_dump()
    except Exception as e:
        raise HTTPException(500, str(e)) from e
