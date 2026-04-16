from __future__ import annotations
from tenacity import retry, stop_after_attempt, wait_exponential
import google.generativeai as genai
from .base import LLMProvider
from ..config import settings


class GeminiProvider(LLMProvider):
    name = "gemini"
    default_model = "gemini-1.5-flash"
    embed_model = "models/text-embedding-004"

    def __init__(self) -> None:
        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY not set")
        genai.configure(api_key=settings.google_api_key)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def complete(self, system: str, user: str, model: str | None = None, temperature: float = 0.0) -> str:
        m = genai.GenerativeModel(model or self.default_model, system_instruction=system)
        resp = m.generate_content(user, generation_config={"temperature": temperature})
        return resp.text or ""

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            r = genai.embed_content(model=self.embed_model, content=t)
            out.append(r["embedding"])
        return out
