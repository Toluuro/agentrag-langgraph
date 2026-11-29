"""Wire the agent together from settings."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver

from .config import Settings, get_settings
from .docs import build_policy_store
from .graph import build_graph
from .providers import get_embeddings, get_llm
from .sql import ReadOnlyDB


def ensure_database(settings: Settings) -> None:
    if not settings.db_path.exists():
        import importlib.util

        from .config import ROOT

        spec = importlib.util.spec_from_file_location("make_db", ROOT / "scripts" / "make_db.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.build_database(settings.db_path)


def build_agent(settings: Settings | None = None):
    s = settings or get_settings()
    ensure_database(s)
    store = build_policy_store(get_embeddings(s), s)
    retriever = store.as_retriever(search_kwargs={"k": s.top_k})
    db = ReadOnlyDB(s.db_path, row_limit=s.sql_row_limit)
    return build_graph(get_llm(s), retriever, db, s, checkpointer=InMemorySaver())
