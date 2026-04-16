from __future__ import annotations
from tenacity import retry, stop_after_attempt, wait_exponential
import anthropic
from .base import LLMProvider
from ..config import settings


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    default_model = "claude-haiku-4-5-20251001"

    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def complete(self, system: str, user: str, model: str | None = None, temperature: float = 0.0) -> str:
        resp = self._client.messages.create(
            model=model or self.default_model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
            temperature=temperature,
        )
        return resp.content[0].text if resp.content else ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("Anthropic does not provide embeddings; use OpenAI or local embedder")
