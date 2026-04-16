from __future__ import annotations
from .base import Retriever
from ..schemas import Chunk, Retrieved


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion over multiple retrievers."""

    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], k_rrf: int = 60) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self._retrievers = retrievers
        self._k_rrf = k_rrf

    def index(self, chunks: list[Chunk]) -> None:
        for r in self._retrievers:
            r.index(chunks)

    def search(self, query: str, k: int) -> list[Retrieved]:
        fused: dict[str, tuple[float, Retrieved]] = {}
        for r in self._retrievers:
            results = r.search(query, k)
            for rank, hit in enumerate(results):
                key = hit.chunk.chunk_id
                contrib = 1.0 / (self._k_rrf + rank + 1)
                if key in fused:
                    fused[key] = (fused[key][0] + contrib, fused[key][1])
                else:
                    fused[key] = (contrib, hit)
        ordered = sorted(fused.values(), key=lambda x: x[0], reverse=True)[:k]
        return [Retrieved(chunk=h.chunk, score=score) for score, h in ordered]
