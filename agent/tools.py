"""Read-only tools. The model supplies a search string and cannot choose a path."""

from __future__ import annotations

from pathlib import Path

from agent.model import AgentError, Tool
from retrieval.retriever import retrieve_documents
from utils.config import TOP_K
from vector_store.vector_db import INDEX_DIR

SCOPES = {
    "search_docs": "docs",
    "search_code": "code",
    "search_issues": "issues",
    "search_all": "all",
}


def search(tool: Tool, query: str, *, index_dir: Path = INDEX_DIR) -> list[dict]:
    """Apply the scope to both FAISS and BM25 before fusion and reranking."""
    if tool not in SCOPES:
        raise ValueError("Unknown search tool")
    try:
        return retrieve_documents(
            query, scope=SCOPES[tool], top_k=min(TOP_K, 5), index_dir=index_dir
        )
    except FileNotFoundError as exc:
        raise AgentError(
            "Index or local model missing. Check the index and model paths.", 503
        ) from exc
