"""Cross-encoder reranking of a bounded pool of retrieved chunks."""

from __future__ import annotations

from threading import Lock
from typing import Dict, List

from utils.config import RERANK_BATCH_SIZE, RERANK_MODEL

_model = None
_model_lock = Lock()
_predict_lock = Lock()


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import CrossEncoder

                _model = CrossEncoder(RERANK_MODEL)
    return _model


def rerank_documents(
    query: str,
    retrieved_docs: List[Dict],
    top_k: int = 8,
) -> List[Dict]:
    """Rerank by query/chunk relevance, retaining all retrieval metadata.

    The default MS MARCO model returns relevance logits (not probabilities).
    Never combine those raw values with BM25 or FAISS scores.
    """
    if top_k <= 0 or not retrieved_docs:
        return []

    pairs = [(query, doc["text"]) for doc in retrieved_docs]
    model = _get_model()
    with _predict_lock:
        scores = model.predict(
            pairs,
            batch_size=RERANK_BATCH_SIZE,
            show_progress_bar=False,
        )

    if len(scores) != len(retrieved_docs):
        raise RuntimeError("Reranker returned an unexpected number of scores")

    scored_docs = [
        {**doc, "rerank_score": float(score), "score": float(score)}
        for doc, score in zip(retrieved_docs, scores)
    ]
    # Keep full scoring precision until sorting. Python's stable sort
    # preserves the earlier retrieval order for tied scores.
    scored_docs.sort(key=lambda doc: doc["rerank_score"], reverse=True)
    return scored_docs[:top_k]
