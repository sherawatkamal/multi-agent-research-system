"""Environment-based configuration. Every field can be set as ``BRIEFING_<FIELD>``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BRIEFING_", env_file=".env", extra="ignore")

    corpus_dir: Path = Path("data/corpus")
    lock_file: Path | None = Path("data/corpus.lock.json")
    checkpoint_db: Path = Path("checkpoints.sqlite")

    llm_provider: Literal["openai-compatible", "anthropic", "mock"] = "mock"
    llm_model: str = ""
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: SecretStr = SecretStr("")
    max_tokens: int = Field(1000, ge=64)
    request_timeout_s: float = Field(180, gt=0)
    max_retries: int = Field(2, ge=0, le=5)

    passages: int = Field(8, ge=1, le=20, description="evidence passages per briefing")
    max_revisions: int = Field(2, ge=0, le=2)
    max_model_calls: int = Field(12, ge=1, description="per briefing")
    deadline_s: float = Field(600, gt=0, description="per briefing, checked before each step")
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None
