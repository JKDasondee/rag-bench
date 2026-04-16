from __future__ import annotations
import hashlib
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from .base import Retriever
from ..schemas import Chunk, Retrieved
from ..config import settings


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, collection: str = "ragbench") -> None:
        self._model = SentenceTransformer(settings.embed_model)
        self._client = chromadb.PersistentClient(
            path=str(settings.ragbench_index_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    @staticmethod
    def _stable_id(c: Chunk) -> str:
        return hashlib.sha1(f"{c.doc_id}|{c.chunk_id}".encode()).hexdigest()[:24]

    def index(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        ids = [self._stable_id(c) for c in chunks]
        existing = set(self._collection.get(ids=ids)["ids"]) if ids else set()
        new = [(i, c) for i, c in zip(ids, chunks) if i not in existing]
        if not new:
            return
        texts = [c.text for _, c in new]
        metas = [{"doc_id": c.doc_id, "chunk_id": c.chunk_id, **c.meta} for _, c in new]
        self._collection.add(ids=[i for i, _ in new], documents=texts, metadatas=metas, embeddings=self._embed(texts))

    def search(self, query: str, k: int) -> list[Retrieved]:
        qe = self._embed([query])
        res = self._collection.query(query_embeddings=qe, n_results=k)
        out: list[Retrieved] = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            chunk = Chunk(
                doc_id=meta.get("doc_id", "?"),
                chunk_id=meta.get("chunk_id", "?"),
                text=doc,
                meta={k: v for k, v in meta.items() if k not in {"doc_id", "chunk_id"}},
            )
            out.append(Retrieved(chunk=chunk, score=1.0 - float(dist)))
        return out
