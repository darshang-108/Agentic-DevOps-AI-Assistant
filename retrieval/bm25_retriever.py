"""Keyword retrieval over the same chunk metadata as the FAISS index."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List

from rank_bm25 import BM25Okapi

# Keep exact DevOps identifiers (e.g. CrashLoopBackOff, HTTP_404,
# docker-compose.yml, --dry-run) and also index their components.
_TOKEN = re.compile(r"(?:--)?[A-Za-z0-9_]+(?:[./:-][A-Za-z0-9_]+)*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")


def tokenize(text: str) -> List[str]:
    """Case-insensitive tokens, retaining identifiers and their components."""
    tokens = []
    for match in _TOKEN.finditer(text):
        original = match.group()
        variants = [original.lower()]
        for part in re.split(r"[^A-Za-z0-9]+", original):
            if not part:
                continue
            variants.append(part.lower())
            variants.extend(piece.lower() for piece in _CAMEL.findall(part))
        # Keep repeated occurrences across the document, but don't count the
        # same variant twice within one occurrence.
        tokens.extend(dict.fromkeys(variants))
    return tokens


class BM25Retriever:
    """Build one in-memory BM25 index from FAISS's metadata rows.

    A chunk's integer ID is its row position in that exact index snapshot.
    No second ingestion, pickle file, or separate document database is needed.
    """

    def __init__(self, metadata: List[Dict]):
        self.metadata = metadata
        corpus = [
            tokenize(
                doc["text"]
                + "\n"
                + str(
                    doc.get("file_path")
                    or doc.get("filename")
                    or doc.get("source")
                    or ""
                )
            )
            for doc in metadata
        ]
        self.postings: dict[str, set[int]] = defaultdict(set)
        for chunk_id, tokens in enumerate(corpus):
            for token in set(tokens):
                self.postings[token].add(chunk_id)
        # BM25Okapi cannot construct a useful model from an empty vocabulary.
        self.model = BM25Okapi(corpus) if self.postings else None

    def search(
        self, query: str, top_k: int = 30, *, allowed: frozenset[int] | None = None
    ) -> List[Dict]:
        """Return only lexical matches; larger BM25 scores rank higher."""
        if top_k <= 0 or self.model is None:
            return []
        query_tokens = list(dict.fromkeys(tokenize(query)))
        candidate_ids = sorted(
            {
                chunk_id
                for token in query_tokens
                for chunk_id in self.postings.get(token, ())
                if allowed is None or chunk_id in allowed
            }
        )
        if not candidate_ids:
            return []

        # Score matching rows rather than scanning every document at query time.
        scores = self.model.get_batch_scores(query_tokens, candidate_ids)
        ranked = sorted(
            zip(candidate_ids, scores), key=lambda pair: (-pair[1], pair[0])
        )

        results = []
        for chunk_id, score in ranked[:top_k]:
            doc = self.metadata[chunk_id]
            result = {
                **doc,
                "chunk_id": chunk_id,
                "source": doc.get("source") or doc.get("file_path") or "unknown",
                "file_path": doc.get("file_path")
                or doc.get("filename")
                or doc.get("source")
                or "unknown",
                "bm25_score": float(score),
                "score": float(score),
            }
            results.append(result)
        return results
