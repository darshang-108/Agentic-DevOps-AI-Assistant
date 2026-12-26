"""
FastAPI application – exposes the RAG pipeline over HTTP with
authentication, rate limiting, structured logging, and error handling.

Endpoints
---------
GET  /        – welcome message (public)
GET  /health  – health check with index status (public)
POST /ask     – ask a question, get an LLM-grounded answer (auth required)
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()

# Ensure the project root is on sys.path so absolute imports work when
# running with ``uvicorn api.main:app`` from the repo root.
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent.graph import run_agent
from agent.model import AgentError
from api.auth import verify_api_key
from api.logger import log_request, setup_logger
from llm.llm_client import generate_answer
from utils.config import AGENT_MODEL, AGENT_TIMEOUT, RAG_MODE

# ── Logger ───────────────────────────────────────────────────────────────────
logger = setup_logger("api")

# ── Rate limiter ─────────────────────────────────────────────────────────────
RATE_LIMIT = os.getenv("RATE_LIMIT", "10/minute")
limiter = Limiter(key_func=get_remote_address)

# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Engineering Knowledge Base",
    description="RAG-powered Q&A over internal engineering documentation.",
    version="3.0.0",
)
app.state.limiter = limiter


# ── Rate-limit error handler ────────────────────────────────────────────────
@app.exception_handler(RateLimitExceeded)
async def _rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"error": f"Rate limit exceeded ({RATE_LIMIT})."},
    )


# ── Global exception handlers ───────────────────────────────────────────────
@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail},
    )


@app.exception_handler(Exception)
async def _generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception: %s\n%s", exc, traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"},
    )


# ── Request / Response models ────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    pipeline: Literal["classic", "agentic"] = "classic"
    include_trace: bool = False

    @field_validator("question")
    @classmethod
    def nonblank(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("Question cannot be blank")
        return question


class Citation(BaseModel):
    id: int
    source: str
    chunk_id: int


class AskResponse(BaseModel):
    question: str
    answer: str
    outcome: Literal["answered", "insufficient_evidence"] | None = None
    sources: list[Citation] | None = None
    trace: list[dict] | None = None


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/")
def root() -> dict:
    """Public welcome endpoint."""
    return {"message": "AI Engineering Knowledge Base API running"}


@app.get("/health")
def health() -> dict:
    """Health check — reports model name and whether the FAISS index is loaded."""
    index_path = Path(PROJECT_ROOT) / "vector_store" / "faiss_index" / "index.faiss"
    return {
        "status": "ok",
        "model": os.getenv("OLLAMA_MODEL", "mistral"),
        "index_loaded": index_path.exists()
        and index_path.with_name("index_metadata.json").exists(),
        "agent_model": AGENT_MODEL,
        "agent_timeout": AGENT_TIMEOUT,
        "retrieval": RAG_MODE,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
    }


@app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
@limiter.limit(RATE_LIMIT)
def ask_endpoint(
    req: AskRequest,
    request: Request,
    _api_key: str = Depends(verify_api_key),
) -> AskResponse:
    """Ask a question and receive an answer grounded in the knowledge base."""
    start = time.perf_counter()
    client_ip = request.client.host if request.client else "unknown"

    try:
        if req.pipeline == "agentic":
            result = run_agent(req.question)
            if not req.include_trace:
                result.pop("trace", None)
            response = AskResponse(question=req.question, **result)
            sources = [item.source for item in response.sources or []]
        else:
            answer = generate_answer(req.question)
            response = AskResponse(question=req.question, answer=answer)
            sources = [
                line.strip()
                for line in answer.rpartition("\nSources:")[2].splitlines()
                if line.strip()
            ]
    except Exception as exc:
        log_request(
            logger,
            endpoint="/ask",
            question=f"[{req.pipeline}]",
            answer_length=0,
            sources=[],
            duration_ms=(time.perf_counter() - start) * 1000,
            status="error",
            ip=client_ip,
            error=type(exc).__name__,
        )
        if isinstance(exc, AgentError):
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        if isinstance(exc, FileNotFoundError):
            raise HTTPException(
                status_code=503, detail="Index or model files missing."
            ) from exc
        raise

    log_request(
        logger,
        endpoint="/ask",
        question=f"[{req.pipeline}]",
        answer_length=len(response.answer),
        sources=sources,
        duration_ms=(time.perf_counter() - start) * 1000,
        status=response.outcome or "success",
        ip=client_ip,
    )
    return response


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
