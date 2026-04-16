from .base import LLMProvider
from .openai_p import OpenAIProvider
from .anthropic_p import AnthropicProvider
from .gemini_p import GeminiProvider


def get_provider(name: str) -> LLMProvider:
    n = name.lower()
    if n == "openai":
        return OpenAIProvider()
    if n == "anthropic":
        return AnthropicProvider()
    if n == "gemini":
        return GeminiProvider()
    raise ValueError(f"unknown provider: {name}")


__all__ = ["LLMProvider", "OpenAIProvider", "AnthropicProvider", "GeminiProvider", "get_provider"]
