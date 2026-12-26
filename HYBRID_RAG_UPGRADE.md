# Hybrid retrieval reference

The LangGraph upgrade includes the V2 retrieval pipeline. See [README.md](README.md)
for startup and indexing.

| RAG_MODE | Candidates | Final order |
| --- | --- | --- |
| dense | FAISS | Squared L2 distance |
| dense_rerank | FAISS | Cross-encoder |
| hybrid | FAISS and BM25 | Reciprocal Rank Fusion |
| hybrid_rerank | FAISS and BM25 | Fusion and cross-encoder |

By default each branch retrieves 30 candidates. Fusion joins rows by index ID
and adds 1 / (60 + rank) for each branch containing the row. The cross-encoder
scores the top 20 distinct results. Scores are relevance logits. Use a labeled
benchmark before comparing quality across settings.

The BM25 index is built in memory per worker from the FAISS metadata. The
cached snapshot refreshes when the sidecar or vector file signature changes.
Pause the API while rebuilding. Use the same MiniLM embedding model as the
existing index. You may provide a local copy of all-MiniLM-L6-v2 with
MINILM_LOCAL_PATH and a local cross-encoder directory with RAG_RERANK_MODEL.

```python
from retrieval.retriever import retrieve_documents

for mode in ("dense", "dense_rerank", "hybrid", "hybrid_rerank"):
    docs = retrieve_documents("Where is the Docker image deployed?",
                              top_k=3, scope="docs", mode=mode)
    print(mode, [(d["source"], d["chunk_id"]) for d in docs])
```

The scopes are all, docs, code and issues. Both retrieval branches apply the same
scope before ranking. On older sidecars code is identified by file extension
and GitHub issues and pull requests by the original source label.
