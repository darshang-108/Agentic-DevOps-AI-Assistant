"""
Vector store module – uses FAISS to store and search document embeddings.

The index is persisted to ``vector_store/faiss_index/`` so it survives
process restarts.
**IMPORTANT**: When new documents are added to ``data/raw_docs/``, the FAISS
index must be rebuilt by re-running the ingestion + embedding pipeline:

    python -m ingestion.load_documents
    python -m ingestion.chunk_documents
    python -m vector_store.vector_db"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np
from langchain_core.documents import Document


# ── Default save path ────────────────────────────────────────────────────────
INDEX_DIR = Path(__file__).resolve().parent / "faiss_index"
INDEX_FILE = INDEX_DIR / "index.faiss"
META_FILE = INDEX_DIR / "index_metadata.json"


def chunk_metadata(chunk: Document) -> dict:
    """Persist the provenance needed to identify documentation, code and issues."""
    fields = ("repo", "type", "filename", "chunk_index", "source", "file_path")
    return {"text": chunk.page_content, **{k: chunk.metadata.get(k) for k in fields}}


def create_vector_store(
    chunks: List[Document],
    index_dir: Path = INDEX_DIR,
) -> faiss.IndexFlatL2:
    """
    Generate embeddings for *chunks*, build a FAISS index, and persist it
    to disk along with a sidecar metadata file.

    Parameters
    ----------
    chunks : List[Document]
        LangChain Document objects to embed and store.
    index_dir : Path
        Directory where the FAISS index and metadata will be saved.

    Returns
    -------
    faiss.IndexFlatL2
        The populated FAISS index.
    """
    # 1. Generate embeddings (cache-aware)
    from embeddings.embedder import generate_embeddings_with_cache

    if not chunks:
        raise ValueError("Cannot build a vector index without chunks")
    embeddings = generate_embeddings_with_cache(chunks)
    print(f"Generated embeddings for {len(chunks)} chunks")

    # 2. Build FAISS index (L2 / Euclidean distance)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype(np.float32))

    # 3. Persist index to disk
    index_dir.mkdir(parents=True, exist_ok=True)
    index_file = index_dir / "index.faiss"
    meta_file = index_dir / "index_metadata.json"

    faiss.write_index(index, str(index_file))

    # 4. Save chunk texts + metadata as sidecar JSON
    metadata = [chunk_metadata(c) for c in chunks]
    meta_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Vector database created successfully")
    print(f"  Index saved to: {index_file}")
    print(f"  Metadata saved to: {meta_file}")
    print(f"  Total vectors: {index.ntotal}  |  Dimension: {dimension}")

    return index


def load_vector_store(
    index_dir: Path = INDEX_DIR,
) -> tuple[faiss.IndexFlatL2, List[Dict]]:
    """
    Load a previously saved FAISS index and its metadata from disk.

    Returns
    -------
    tuple
        ``(index, metadata_list)`` where *metadata_list* contains dicts with
        ``text``, ``source``, and ``file_path`` for every stored vector.
    """
    index_file = index_dir / "index.faiss"
    meta_file = index_dir / "index_metadata.json"

    if not index_file.exists():
        raise FileNotFoundError(f"FAISS index not found at {index_file}")

    index = faiss.read_index(str(index_file))
    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    if not isinstance(metadata, list) or index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and chunk metadata are out of sync; rebuild the index"
        )
    return index, metadata


def search_loaded(
    index: faiss.IndexFlatL2,
    metadata: List[Dict],
    query_embedding: np.ndarray,
    top_k: int = 5,
    allowed: frozenset[int] | None = None,
) -> List[Dict]:
    """Search an already-loaded L2 index and preserve its metadata row IDs."""
    if top_k <= 0 or index.ntotal == 0:
        return []
    if index.ntotal != len(metadata):
        raise ValueError("FAISS index and chunk metadata are out of sync")
    query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
    if query_vec.shape[1] != index.d:
        raise ValueError("Query embedding dimension does not match the FAISS index")
    if allowed is None:
        distances, indices = index.search(query_vec, min(top_k, index.ntotal))
    else:
        if not allowed:
            return []
        # Filter before taking the top-k so rare code/issue matches survive.
        selector = faiss.IDSelectorBatch(np.fromiter(allowed, dtype=np.int64))
        params = faiss.SearchParameters(sel=selector)
        distances, indices = index.search(
            query_vec, min(top_k, len(allowed)), params=params
        )

    results = []
    for distance, chunk_id in zip(distances[0], indices[0]):
        chunk_id = int(chunk_id)
        if chunk_id < 0:
            continue
        doc = metadata[chunk_id]
        results.append(
            {
                **doc,
                "chunk_id": chunk_id,
                "source": doc.get("source") or doc.get("file_path") or "unknown",
                "file_path": doc.get("file_path") or doc.get("source") or "unknown",
                "dense_distance": float(distance),
                # FAISS L2 is smaller-is-better; expose a larger-is-better score.
                "score": -float(distance),
            }
        )
    return results


def search(
    query_embedding: np.ndarray,
    top_k: int = 5,
    index_dir: Path = INDEX_DIR,
) -> List[Dict]:
    """Legacy search API: score remains the original FAISS L2 distance."""
    index, metadata = load_vector_store(index_dir)
    results = search_loaded(index, metadata, query_embedding, top_k)
    return [{**doc, "score": doc["dense_distance"]} for doc in results]


# ── Run directly to test the full pipeline ───────────────────────────────────
if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from utils.config import RAW_DOCS_DIR
    from ingestion.load_documents import load_documents
    from ingestion.chunk_documents import chunk_documents

    # Full pipeline: load → chunk → embed → store
    docs = load_documents(RAW_DOCS_DIR)
    print(f"Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunks")

    index = create_vector_store(chunks)
