from __future__ import annotations
from .chunker import chunk_pdf, chunk_text


def fetch_arxiv(query: str, max_results: int, out_dir):
    from .arxiv_source import fetch_arxiv as _impl
    return _impl(query, max_results, out_dir)


__all__ = ["fetch_arxiv", "chunk_pdf", "chunk_text"]
