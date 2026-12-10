"""
Application Configuration
=========================
Loads settings from environment variables using pydantic-settings.
All sensitive values (API keys, DB credentials) come from .env file.
"""

from pathlib import Path
from pydantic_settings import BaseSettings
from typing import Optional

_ENV_FILE = str(Path(__file__).resolve().parent.parent / ".env")


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- Database (PostgreSQL + pgvector) ---
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/edi_project"
    DATABASE_URL_SYNC: str = "postgresql://postgres:postgres@localhost:5432/edi_project"
    USE_POSTGRES: bool = True

    # --- External Retrieval APIs ---
    GITHUB_TOKEN: Optional[str] = None
    SEMANTIC_SCHOLAR_API_KEY: Optional[str] = None

    # --- External LLM Provider ---
    LLM_PROVIDER: str = "gemini"  # "gemini", "openai", or "none"
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    LLM_MODEL: Optional[str] = None  # Optional generic override for active provider model
    LLM_TIMEOUT: Optional[float] = None  # Optional alias for LLM_TIMEOUT_SECONDS
    LLM_TIMEOUT_SECONDS: float = 20.0
    LLM_MAX_RETRIES: int = 2

    # --- Embedding Model ---
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    VECTOR_DIMENSION: int = 384

    # --- Search Settings ---
    DEFAULT_TOP_K: int = 10

    # --- Server ---
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    class Config:
        env_file = _ENV_FILE
        env_file_encoding = "utf-8"
        extra = "ignore"


# Singleton settings instance
settings = Settings()
