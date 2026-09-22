from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    knowledge_file: str = "app/knowledge/eastern_sands.json"
    faq_file: str = "app/knowledge/ES_FAQ_Database.json"

    chat_mode: str = "local"
    llm_provider: str = "openai"
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: Optional[str] = None
    anthropic_model: str = "claude-3-5-haiku-20241022"
    llm_timeout_seconds: float = 30.0

    allowed_origins: str = "http://127.0.0.1:5500,http://localhost:5500"

    @property
    def knowledge_path(self) -> Path:
        return Path(self.knowledge_file)

    @property
    def faq_path(self) -> Path:
        return Path(self.faq_file)

    @property
    def allowed_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
