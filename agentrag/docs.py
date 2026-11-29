"""Policy documents: chunk by Markdown section and keep a synced Chroma index."""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

from .config import Settings, get_settings


def load_policies(folder: Path) -> list[Document]:
    splitter = MarkdownHeaderTextSplitter([("#", "title"), ("##", "section")], strip_headers=True)
    chunks = []
    for path in sorted(folder.glob("*.md")):
        for part in splitter.split_text(path.read_text(encoding="utf-8")):
            title = part.metadata.get("title", path.stem)
            section = part.metadata.get("section", "Overview")
            text = f"{title} > {section}\n{part.page_content.strip()}"
            cid = hashlib.sha1(text.encode()).hexdigest()[:16]
            chunks.append(Document(id=cid, page_content=text,
                                   metadata={"id": cid, "source": path.name, "section": section}))
    return chunks


def build_policy_store(embeddings: Embeddings, settings: Settings | None = None) -> Chroma:
    """Open the persisted index and embed only new/changed sections."""
    s = settings or get_settings()
    chunks = load_policies(s.policies_dir)
    s.store_dir.mkdir(parents=True, exist_ok=True)
    store = Chroma(collection_name=s.collection, embedding_function=embeddings,
                   persist_directory=str(s.store_dir), collection_metadata={"hnsw:space": "cosine"})
    existing = set(store.get(include=[])["ids"])
    wanted = {c.metadata["id"]: c for c in chunks}
    if stale := list(existing - wanted.keys()):
        store.delete(ids=stale)
    if new := [wanted[i] for i in wanted.keys() - existing]:
        store.add_documents(new, ids=[d.metadata["id"] for d in new])
    return store
