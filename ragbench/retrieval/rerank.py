from __future__ import annotations
from abc import ABC, abstractmethod
from ..schemas import Retrieved
from ..config import settings


class Reranker(ABC):
    name: str

    @abstractmethod
    def rerank(self, query: str, hits: list[Retrieved], top_k: int) -> list[Retrieved]: ...


class NoOpReranker(Reranker):
    name = "none"

    def rerank(self, query: str, hits: list[Retrieved], top_k: int) -> list[Retrieved]:
        return hits[:top_k]


class CohereReranker(Reranker):
    name = "cohere-rerank-v3"

    def __init__(self, model: str = "rerank-english-v3.0") -> None:
        import cohere

        if not settings.cohere_api_key:
            raise RuntimeError("COHERE_API_KEY not set")
        self._client = cohere.Client(settings.cohere_api_key)
        self._model = model

    def rerank(self, query: str, hits: list[Retrieved], top_k: int) -> list[Retrieved]:
        if not hits:
            return []
        docs = [h.chunk.text for h in hits]
        resp = self._client.rerank(model=self._model, query=query, documents=docs, top_n=top_k)
        out: list[Retrieved] = []
        for r in resp.results:
            h = hits[r.index]
            out.append(Retrieved(chunk=h.chunk, score=float(r.relevance_score)))
        return out
