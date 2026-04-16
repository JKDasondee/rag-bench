from __future__ import annotations
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    google_api_key: str | None = None
    cohere_api_key: str | None = None
    voyage_api_key: str | None = None

    ragbench_data_dir: Path = Path("./corpus")
    ragbench_index_dir: Path = Path("./.chroma")
    ragbench_report_dir: Path = Path("./reports")

    embed_model: str = "BAAI/bge-small-en-v1.5"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"

    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 10
    rerank_top_k: int = 5

    def ensure_dirs(self) -> None:
        for p in (self.ragbench_data_dir, self.ragbench_index_dir, self.ragbench_report_dir):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
