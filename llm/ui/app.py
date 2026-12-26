"""Streamlit client for the classic and agentic DevOps assistant."""

from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
st.set_page_config(page_title="DevOps AI Assistant", page_icon="🔎", layout="centered")
API = os.getenv("DEVOPS_API_URL", "http://localhost:8000").rstrip("/")
st.session_state.setdefault("messages", [])


def _health() -> dict:
    try:
        response = requests.get(f"{API}/health", timeout=4)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return {}


def _assistant_message(data: dict) -> dict:
    answer = data["answer"]
    if "sources" in data:
        sources = [
            f"[{s['id']}] {s['source']} · row {s['chunk_id']}" for s in data["sources"]
        ]
    else:
        # V2 sends newline-separated paths and sometimes a model-written footer.
        body, marker, tail = answer.rpartition("\nSources:")
        if marker:
            answer = body.split("**Sources:**")[0].strip()
        sources = [s.strip() for s in tail.splitlines() if s.strip()]
    return {
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "trace": data.get("trace", []),
    }


def _describe(event: dict) -> str:
    step = event["step"]
    if step in {"plan", "rewrite"}:
        return ("Selected " if step == "plan" else "Revised search using ") + event[
            "tool"
        ]
    if step == "search":
        return f"{event['tool']} returned {event['count']} chunks"
    if step == "grade":
        verdict = "enough evidence" if event["sufficient"] else "more evidence needed"
        return f"Selected {event['count']} chunks · {verdict}"
    if step == "draft":
        return f"Drafted {event['count']} answer points"
    if step == "verify":
        return (
            "Evidence check passed" if event["supported"] else "Evidence check failed"
        )
    return "Stopped with insufficient evidence"


def _render(message: dict) -> None:
    st.markdown(message["content"])
    if message.get("sources"):
        with st.expander(f"Sources ({len(message['sources'])})"):
            for source in message["sources"]:
                st.text(source)
    if message.get("trace"):
        with st.expander("Agent activity"):
            for event in message["trace"]:
                st.text(_describe(event))


with st.sidebar:
    pipeline = st.radio(
        "Answer mode",
        ["agentic", "classic"],
        format_func=lambda x: "LangGraph agent" if x == "agentic" else "Classic RAG",
    )
    show_trace = st.checkbox(
        "Show agent activity", value=True, disabled=pipeline == "classic"
    )
    key = st.text_input("API key", type="password", value=os.getenv("API_KEY", ""))
    health = _health()
    if health:
        model = health.get("agent_model" if pipeline == "agentic" else "model")
        st.caption(f"Model · {model or 'unknown'}")
        st.caption(f"Retrieval · {health.get('retrieval', 'unknown')}")
        if not health.get("index_loaded"):
            st.warning("Index missing. Run python -m vector_store.vector_db.")
    else:
        st.warning("Cannot reach the API. Check DEVOPS_API_URL.")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("DevOps AI Assistant")
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        _render(message)

if prompt := st.chat_input("Ask about your indexed project", max_chars=4000):
    user = {"role": "user", "content": prompt}
    st.session_state.messages.append(user)
    with st.chat_message("user"):
        _render(user)
    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "Searching and checking evidence…"
                if pipeline == "agentic"
                else "Searching…"
            ):
                response = requests.post(
                    f"{API}/ask",
                    json={
                        "question": prompt,
                        "pipeline": pipeline,
                        "include_trace": show_trace and pipeline == "agentic",
                    },
                    headers={"x-api-key": key} if key else {},
                    timeout=(5, int(health.get("agent_timeout", 420)) + 30),
                )
                response.raise_for_status()
                message = _assistant_message(response.json())
            _render(message)
            st.session_state.messages.append(message)
        except requests.HTTPError as exc:
            try:
                error = exc.response.json().get("error")
            except ValueError:
                error = None
            st.error(error or f"Request failed (HTTP {exc.response.status_code}).")
        except requests.Timeout:
            st.error("Request timed out. Check Ollama or try classic mode.")
        except requests.RequestException:
            st.error("Could not reach the backend.")
