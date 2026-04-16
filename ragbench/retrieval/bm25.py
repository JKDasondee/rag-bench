from __future__ import annotations
import re
from rank_bm25 import BM25Okapi
from .base import Retriever
from ..schemas import Chunk, Retrieved


_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _tok(s: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(s)]


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        tokens = [_tok(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokens)

    def search(self, query: str, k: int) -> list[Retrieved]:
        if self._bm25 is None:
            raise RuntimeError("BM25 not indexed")
        scores = self._bm25.get_scores(_tok(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [Retrieved(chunk=self._chunks[i], score=float(scores[i])) for i in top]
