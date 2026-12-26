"""
Centralized configuration for the AI Engineering Knowledge Base.
All tuneable parameters live here so every other module stays clean.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
RAW_DOCS_DIR = BASE_DIR / "data" / "raw_docs"
PROCESSED_DOCS_DIR = BASE_DIR / "data" / "processed_docs"
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE = 512          # tokens / characters per chunk
CHUNK_OVERLAP = 64        # overlap between consecutive chunks

# ── Embeddings ───────────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"   # SentenceTransformers model
EMBEDDING_DIMENSION = 384                     # output dim for the model above

# ── Vector DB ────────────────────────────────────────────────────────────────
VECTOR_DB_BACKEND = "faiss"
CHROMA_COLLECTION_NAME = "engineering_kb"

# ── Retrieval ────────────────────────────────────────────────────────────────
def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


RAG_MODE = os.getenv("RAG_MODE", "hybrid_rerank").strip().lower()
if RAG_MODE not in {"dense", "dense_rerank", "hybrid", "hybrid_rerank"}:
    raise ValueError(f"Unsupported RAG_MODE: {RAG_MODE}")

TOP_K = _positive_int("RAG_TOP_K", 8)
DENSE_CANDIDATES = _positive_int("RAG_DENSE_CANDIDATES", 30)
BM25_CANDIDATES = _positive_int("RAG_BM25_CANDIDATES", 30)
RRF_K = _positive_int("RAG_RRF_K", 60)
RERANK_CANDIDATES = _positive_int("RAG_RERANK_CANDIDATES", 20)
RERANK_BATCH_SIZE = _positive_int("RAG_RERANK_BATCH_SIZE", 16)
RERANK_MODEL = os.getenv(
    "RAG_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# ── LLM ──────────────────────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")  # "openai" | "ollama"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST") or "http://localhost:11434"
if "://" not in OLLAMA_BASE_URL:
    OLLAMA_BASE_URL = "http://" + OLLAMA_BASE_URL
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

# ── API ──────────────────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# LangGraph limits apply per request. The four retrieval modes stay independent.
AGENT_MAX_SEARCHES = _positive_int("AGENT_MAX_SEARCHES", 3)
if AGENT_MAX_SEARCHES > 5:
    raise ValueError("AGENT_MAX_SEARCHES must be between 1 and 5")
AGENT_TIMEOUT = _positive_int("AGENT_TIMEOUT_SECONDS", 420)
AGENT_MODEL = os.getenv("AGENT_MODEL") or OLLAMA_MODEL
