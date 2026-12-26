"""Rank-based fusion for heterogeneous retrieval scores."""

from __future__ import annotations

from typing import Dict, List


def reciprocal_rank_fusion(
    dense_results: List[Dict],
    sparse_results: List[Dict],
    k: int = 60,
) -> List[Dict]:
    """Merge by chunk ID: RRF(d) = sum(1 / (k + rank(d))).

    Ranks are one-based. FAISS distances and BM25 scores are deliberately
    not added together because their scales and directions are different.
    """
    if k <= 0:
        raise ValueError("RRF k must be positive")

    merged: dict[int, Dict] = {}

    for name, results in (("dense", dense_results), ("bm25", sparse_results)):
        seen: set[int] = set()
        for rank, doc in enumerate(results, start=1):
            chunk_id = doc["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)

            if chunk_id not in merged:
                merged[chunk_id] = {**doc, "rrf_score": 0.0}
            entry = merged[chunk_id]
            entry[f"{name}_rank"] = rank
            if name == "dense" and "dense_distance" in doc:
                entry["dense_distance"] = doc["dense_distance"]
            if name == "bm25" and "bm25_score" in doc:
                entry["bm25_score"] = doc["bm25_score"]
            entry["rrf_score"] += 1.0 / (k + rank)

    for doc in merged.values():
        doc["score"] = doc["rrf_score"]

    return sorted(
        merged.values(),
        key=lambda doc: (-doc["rrf_score"], doc["chunk_id"]),
    )
