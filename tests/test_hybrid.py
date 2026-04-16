from ragbench.schemas import Chunk, Retrieved
from ragbench.retrieval.base import Retriever
from ragbench.retrieval.hybrid import HybridRetriever


class _Fake(Retriever):
    def __init__(self, name: str, ordering: list[str]):
        self.name = name
        self._order = ordering
        self._chunks: dict[str, Chunk] = {}

    def index(self, chunks):
        self._chunks = {c.chunk_id: c for c in chunks}

    def search(self, query, k):
        return [Retrieved(chunk=self._chunks[cid], score=1.0 / (i + 1))
                for i, cid in enumerate(self._order) if cid in self._chunks][:k]


def test_rrf_fuses_rankings():
    chunks = [Chunk(doc_id="d", chunk_id=f"d::{i}", text=f"t{i}") for i in range(3)]
    a = _Fake("a", ["d::0", "d::1", "d::2"])
    b = _Fake("b", ["d::1", "d::2", "d::0"])
    hybrid = HybridRetriever([a, b])
    hybrid.index(chunks)
    hits = hybrid.search("q", k=3)
    assert hits[0].chunk.chunk_id == "d::1"
    assert {h.chunk.chunk_id for h in hits} == {"d::0", "d::1", "d::2"}
