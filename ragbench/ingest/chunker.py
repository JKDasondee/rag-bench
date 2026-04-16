from __future__ import annotations
from pathlib import Path
import re
import fitz
from ..schemas import Chunk
from ..config import settings


_WS = re.compile(r"\s+")


def _clean(s: str) -> str:
    return _WS.sub(" ", s).strip()


def chunk_text(text: str, doc_id: str, size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    text = _clean(text)
    if not text:
        return []
    words = text.split(" ")
    chunks: list[Chunk] = []
    i, idx = 0, 0
    step = max(size - overlap, 1)
    while i < len(words):
        piece = " ".join(words[i : i + size])
        if piece.strip():
            chunks.append(Chunk(doc_id=doc_id, chunk_id=f"{doc_id}::{idx}", text=piece))
            idx += 1
        i += step
    return chunks


def chunk_pdf(path: Path) -> list[Chunk]:
    doc_id = path.stem
    out: list[Chunk] = []
    with fitz.open(path) as pdf:
        for page_num, page in enumerate(pdf):
            page_text = page.get_text("text")
            for c in chunk_text(page_text, f"{doc_id}::p{page_num}"):
                c.meta["source"] = str(path.name)
                c.meta["page"] = page_num
                out.append(c)
    return out
