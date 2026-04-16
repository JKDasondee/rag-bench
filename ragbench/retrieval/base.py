from __future__ import annotations
from abc import ABC, abstractmethod
from ..schemas import Chunk, Retrieved


class Retriever(ABC):
    name: str

    @abstractmethod
    def index(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int) -> list[Retrieved]: ...
