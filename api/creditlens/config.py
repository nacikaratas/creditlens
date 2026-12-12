from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5435/creditlens"
    cors_origins: str = "http://localhost:3004"
    model_path: Path = Path("models")
    registry_ttl_seconds: float = 5.0
    # template (default, no key needed) or openai (any OpenAI-compatible endpoint: Gemini, Groq, Ollama)
    notice_writer: Literal["template", "openai"] = "template"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_api_key: str = ""
    llm_model: str = "gemini-2.0-flash"

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
