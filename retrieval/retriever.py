"""Hybrid retrieval: FAISS + BM25 + RRF + optional cross-encoder reranking."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from retrieval.bm25_retriever import BM25Retriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.scopes import kind
from retrieval.reranker import rerank_documents
from utils.config import (
    BM25_CANDIDATES,
    DENSE_CANDIDATES,
    RAG_MODE,
    RERANK_CANDIDATES,
    RRF_K,
    TOP_K,
)
from vector_store.vector_db import INDEX_DIR, load_vector_store, search_loaded

MODES = {"dense", "dense_rerank", "hybrid", "hybrid_rerank"}


def embed_query(query: str):
    """Load the embedding model only when dense retrieval is actually needed."""
    from embeddings.embedder import embed_query as encode

    return encode(query)


def _file_signature(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


@lru_cache(maxsize=1)
def _load_snapshot(index_dir: Path, signature: tuple):
    """Cache FAISS and its metadata; build the lexical index from those rows.

    The signature changes after an index rebuild or incremental add. The
    cache is process-local. Ingestion should run while the API is stopped.
    """
    index, metadata = load_vector_store(index_dir)
    if signature != _snapshot_signature(index_dir):
        raise RuntimeError("Index changed during load; retry after ingestion completes")
    return index, metadata


@lru_cache(maxsize=1)
def _load_bm25(index_dir: Path, signature: tuple) -> BM25Retriever:
    _, metadata = _load_snapshot(index_dir, signature)
    return BM25Retriever(metadata)


@lru_cache(maxsize=3)
def _scope_rows(index_dir: Path, signature: tuple, scope: str) -> frozenset[int]:
    _, metadata = _load_snapshot(index_dir, signature)
    return frozenset(i for i, doc in enumerate(metadata) if kind(doc) == scope)


def _snapshot_signature(index_dir: Path) -> tuple:
    return (
        _file_signature(index_dir / "index.faiss"),
        _file_signature(index_dir / "index_metadata.json"),
    )


def _deduplicate(results: List[Dict]) -> List[Dict]:
    """Remove repeated copies of the same chunk from the same source."""
    seen = set()
    unique = []
    for doc in results:
        key = (
            doc["text"],
            doc.get("source"),
            doc.get("file_path"),
            doc.get("repo"),
            doc.get("filename"),
        )
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique


def retrieve_documents(
    query: str,
    top_k: int = TOP_K,
    *,
    mode: str = RAG_MODE,
    scope: str = "all",
    index_dir: Path = INDEX_DIR,
) -> List[Dict]:
    """Return up to top_k chunks, with ranking diagnostics and source metadata.

    Modes support apples-to-apples experiments with dense-only, dense plus
    reranking, hybrid-only and hybrid plus reranking retrieval.
    """
    if scope not in {"all", "code", "docs", "issues"}:
        raise ValueError(f"Invalid search scope: {scope}")
    if mode not in MODES:
        raise ValueError(f"Unsupported RAG mode: {mode}")
    query = query.strip()
    if not query or top_k <= 0:
        return []

    index_dir = Path(index_dir).resolve()
    signature = _snapshot_signature(index_dir)
    index, metadata = _load_snapshot(index_dir, signature)
    if not metadata:
        return []

    allowed = None if scope == "all" else _scope_rows(index_dir, signature, scope)
    if allowed is not None and not allowed:
        return []

    use_hybrid = mode in {"hybrid", "hybrid_rerank"}
    use_reranker = mode in {"dense_rerank", "hybrid_rerank"}

    # Retrieve more candidates than the final context size, allowing the
    # reranker to actually select better chunks instead of merely reordering.
    pool_size = max(top_k, RERANK_CANDIDATES) if use_reranker else top_k
    query_embedding = embed_query(query)
    dense = search_loaded(
        index,
        metadata,
        query_embedding,
        top_k=max(DENSE_CANDIDATES, pool_size),
        allowed=allowed,
    )

    if use_hybrid:
        sparse = _load_bm25(index_dir, signature).search(
            query, top_k=max(BM25_CANDIDATES, pool_size), allowed=allowed
        )
        candidates = reciprocal_rank_fusion(dense, sparse, k=RRF_K)
    else:
        candidates = [
            {**doc, "dense_rank": rank} for rank, doc in enumerate(dense, start=1)
        ]

    candidates = _deduplicate(candidates)

    if use_reranker:
        return rerank_documents(query, candidates[:pool_size], top_k=top_k)
    return candidates[:top_k]


def format_context(results: List[Dict]) -> str:
    """Render source-labelled chunks; never expose ranking scores as facts."""
    return "\n\n---\n\n".join(
        f"Source: {doc['source']}\n"
        f"File: {doc.get('file_path') or doc['source']}\n"
        f"Content:\n{doc['text']}"
        for doc in results
    )


if __name__ == "__main__":
    while True:
        query = input("\nEnter search query (or 'exit'): ").strip()
        if query.lower() == "exit":
            break
        for doc in retrieve_documents(query):
            print(f"\nSource: {doc['source']}")
            print(f"Rank score: {doc['score']:.4f}")
            print(doc["text"][:300])
            print("-" * 50)
