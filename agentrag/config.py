"""Configuration from environment variables / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini").lower())
    gemini_chat_model: str = field(default_factory=lambda: _env("GEMINI_CHAT_MODEL", "gemini-3.5-flash"))
    gemini_embed_model: str = field(default_factory=lambda: _env("GEMINI_EMBED_MODEL", "gemini-embedding-001"))
    ollama_chat_model: str = field(default_factory=lambda: _env("OLLAMA_CHAT_MODEL", "llama3.2"))
    ollama_embed_model: str = field(default_factory=lambda: _env("OLLAMA_EMBED_MODEL", "nomic-embed-text"))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))

    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    max_retrieval_attempts: int = field(default_factory=lambda: int(_env("MAX_RETRIEVAL_ATTEMPTS", "2")))
    max_sql_attempts: int = field(default_factory=lambda: int(_env("MAX_SQL_ATTEMPTS", "3")))
    sql_row_limit: int = field(default_factory=lambda: int(_env("SQL_ROW_LIMIT", "50")))

    policies_dir: Path = field(default_factory=lambda: Path(_env("POLICIES_DIR", str(ROOT / "data" / "policies"))))
    db_path: Path = field(default_factory=lambda: Path(_env("DB_PATH", str(ROOT / "data" / "store.db"))))
    store_root: Path = field(default_factory=lambda: Path(_env("STORE_DIR", str(ROOT / ".chroma"))))
    collection: str = field(default_factory=lambda: _env("COLLECTION", "agentrag-policies"))

    @property
    def store_dir(self) -> Path:
        return self.store_root / self.provider


def get_settings() -> Settings:
    return Settings()
