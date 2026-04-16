from __future__ import annotations
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    doc_id: str
    chunk_id: str
    text: str
    meta: dict = Field(default_factory=dict)


class Retrieved(BaseModel):
    chunk: Chunk
    score: float


class Answer(BaseModel):
    question: str
    answer: str
    contexts: list[Retrieved]
    provider: str
    model: str
    latency_ms: float


class EvalResult(BaseModel):
    faithfulness: float
    answer_relevance: float
    context_precision: float
    context_recall: float

    def mean(self) -> float:
        return (
            self.faithfulness + self.answer_relevance + self.context_precision + self.context_recall
        ) / 4.0


class BenchmarkRow(BaseModel):
    retriever: str
    reranker: str
    provider: str
    model: str
    n_queries: int
    faithfulness: float
    answer_relevance: float
    context_precision: float
    context_recall: float
    mean_score: float
    avg_latency_ms: float
