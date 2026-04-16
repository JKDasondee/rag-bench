from ragbench.schemas import Chunk
from ragbench.retrieval.bm25 import BM25Retriever


def test_bm25_ranks_matching_chunk_first():
    chunks = [
        Chunk(doc_id="d", chunk_id="d::0", text="the capital of france is paris"),
        Chunk(doc_id="d", chunk_id="d::1", text="pandas is a python library for dataframes"),
        Chunk(doc_id="d", chunk_id="d::2", text="retrieval augmented generation uses external context"),
    ]
    r = BM25Retriever()
    r.index(chunks)
    hits = r.search("paris france capital", k=3)
    assert hits[0].chunk.chunk_id == "d::0"


def test_bm25_handles_no_match():
    chunks = [Chunk(doc_id="d", chunk_id="d::0", text="alpha beta gamma")]
    r = BM25Retriever()
    r.index(chunks)
    hits = r.search("delta epsilon", k=1)
    assert len(hits) == 1
