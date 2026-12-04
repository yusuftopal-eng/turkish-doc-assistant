from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DOCQA_", extra="ignore")

    data_dir: Path = Path("data")
    anthropic_api_key: str | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    model: str = "claude-haiku-5-5"
    max_answer_tokens: int = 800
    # Empty = lexical search only. Recommended: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    embedding_model: str = ""
    chunk_chars: int = 900
    top_k: int = 5
    max_upload_mb: int = 20

    @property
    def db_path(self) -> Path:
        return self.data_dir / "docqa.sqlite3"


@lru_cache
def get_settings() -> Settings:
    return Settings()
