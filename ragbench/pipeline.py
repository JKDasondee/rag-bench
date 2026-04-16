from __future__ import annotations
import time
from pathlib import Path
from .config import settings
from .schemas import Answer, BenchmarkRow, Chunk
from .ingest import chunk_pdf, chunk_text
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever, NoOpReranker, CohereReranker
from .retrieval.base import Retriever
from .retrieval.rerank import Reranker
from .providers import get_provider
from .providers.base import LLMProvider
from .prompts import RAG_SYSTEM, RAG_USER_TMPL
from .eval import evaluate


def build_retriever(kind: str) -> Retriever:
    k = kind.lower()
    if k == "bm25":
        return BM25Retriever()
    if k == "dense":
        return DenseRetriever()
    if k == "hybrid":
        return HybridRetriever([BM25Retriever(), DenseRetriever()])
    raise ValueError(f"unknown retriever: {kind}")


def build_reranker(kind: str) -> Reranker:
    k = kind.lower()
    if k in {"none", "noop", ""}:
        return NoOpReranker()
    if k == "cohere":
        return CohereReranker()
    raise ValueError(f"unknown reranker: {kind}")


def ingest_dir(data_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in sorted(data_dir.glob("*.pdf")):
        chunks.extend(chunk_pdf(p))
    for p in sorted(data_dir.glob("*.txt")):
        chunks.extend(chunk_text(p.read_text(encoding="utf-8", errors="ignore"), p.stem))
    return chunks


def answer_query(
    question: str,
    retriever: Retriever,
    reranker: Reranker,
    provider: LLMProvider,
    model: str | None,
    top_k: int,
    rerank_top_k: int,
) -> Answer:
    t0 = time.perf_counter()
    hits = retriever.search(question, top_k)
    hits = reranker.rerank(question, hits, rerank_top_k)
    context = "\n\n".join(f"[{h.chunk.doc_id}::{h.chunk.chunk_id}] {h.chunk.text}" for h in hits)
    ans = provider.complete(RAG_SYSTEM, RAG_USER_TMPL.format(context=context, question=question), model=model)
    dt = (time.perf_counter() - t0) * 1000.0
    return Answer(
        question=question,
        answer=ans,
        contexts=hits,
        provider=provider.name,
        model=model or provider.default_model,
        latency_ms=dt,
    )


def run_benchmark(
    questions: list[dict],
    retriever_kind: str,
    reranker_kind: str,
    provider_name: str,
    judge_name: str,
    model: str | None = None,
    top_k: int | None = None,
    rerank_top_k: int | None = None,
) -> BenchmarkRow:
    settings.ensure_dirs()
    top_k = top_k or settings.top_k
    rerank_top_k = rerank_top_k or settings.rerank_top_k

    retriever = build_retriever(retriever_kind)
    reranker = build_reranker(reranker_kind)
    provider = get_provider(provider_name)
    judge = get_provider(judge_name)

    chunks = ingest_dir(settings.ragbench_data_dir)
    if not chunks:
        raise RuntimeError(f"no chunks found in {settings.ragbench_data_dir}")
    retriever.index(chunks)

    f_sum = r_sum = cp_sum = cr_sum = lat_sum = 0.0
    n = len(questions)
    for q in questions:
        ans = answer_query(q["question"], retriever, reranker, provider, model, top_k, rerank_top_k)
        ev = evaluate(ans, q["ground_truth"], judge)
        f_sum += ev.faithfulness
        r_sum += ev.answer_relevance
        cp_sum += ev.context_precision
        cr_sum += ev.context_recall
        lat_sum += ans.latency_ms

    return BenchmarkRow(
        retriever=retriever.name,
        reranker=reranker.name,
        provider=provider.name,
        model=model or provider.default_model,
        n_queries=n,
        faithfulness=f_sum / n,
        answer_relevance=r_sum / n,
        context_precision=cp_sum / n,
        context_recall=cr_sum / n,
        mean_score=(f_sum + r_sum + cp_sum + cr_sum) / (4 * n),
        avg_latency_ms=lat_sum / n,
    )
