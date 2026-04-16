from __future__ import annotations
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    name: str
    default_model: str

    @abstractmethod
    def complete(self, system: str, user: str, model: str | None = None, temperature: float = 0.0) -> str: ...

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...
