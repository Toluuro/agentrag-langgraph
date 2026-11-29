"""Model factory: the only place that knows which LLM vendor is in use.

Swapping Gemini for a local Ollama model is a one-line change in .env
(LLM_PROVIDER=ollama). The rest of the app depends only on LangChain's
BaseChatModel / Embeddings interfaces.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from .config import Settings, get_settings


def _require_google_key() -> None:
    import os

    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add a key from "
            "https://aistudio.google.com/apikey, or set LLM_PROVIDER=ollama to run locally."
        )


def get_llm(settings: Settings | None = None, temperature: float = 0.0) -> BaseChatModel:
    s = settings or get_settings()
    if s.provider == "gemini":
        _require_google_key()
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=s.gemini_chat_model, temperature=temperature)
    if s.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=s.ollama_chat_model, base_url=s.ollama_base_url, temperature=temperature)
    raise ValueError(f"Unknown LLM_PROVIDER '{s.provider}'. Use 'gemini' or 'ollama'.")


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    s = settings or get_settings()
    if s.provider == "gemini":
        _require_google_key()
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=s.gemini_embed_model)
    if s.provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=s.ollama_embed_model, base_url=s.ollama_base_url)
    raise ValueError(f"Unknown LLM_PROVIDER '{s.provider}'. Use 'gemini' or 'ollama'.")
