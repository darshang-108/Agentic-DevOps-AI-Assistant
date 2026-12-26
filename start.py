"""Run the local API and Streamlit together. Ctrl+C shuts down both."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from utils.config import AGENT_MODEL, API_PORT, BASE_DIR, OLLAMA_BASE_URL
from vector_store.vector_db import INDEX_FILE, META_FILE


def _module(*args: str) -> list[str]:
    return [sys.executable, "-m", *args]


def _check_ollama() -> None:
    try:
        resp = httpx.get(
            OLLAMA_BASE_URL.rstrip("/") + "/api/tags", timeout=5, trust_env=False
        )
        resp.raise_for_status()
        installed = {m["name"] for m in resp.json()["models"]}
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise SystemExit(
            "Start Ollama or set OLLAMA_BASE_URL in .env, then retry."
        ) from exc
    if AGENT_MODEL not in installed and AGENT_MODEL + ":latest" not in installed:
        raise SystemExit(f"Missing model. Run ollama pull {AGENT_MODEL} and retry.")


def _index() -> None:
    if INDEX_FILE.exists() != META_FILE.exists():
        raise SystemExit(
            "Incomplete index. Restore both files or rebuild with python -m ingestion.build_index."
        )
    if not INDEX_FILE.exists():
        print("Building the first index from data/raw_docs ...", flush=True)
        subprocess.run(_module("vector_store.vector_db"), check=True)


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main() -> None:
    os.chdir(BASE_DIR)
    _check_ollama()
    _index()
    url = f"http://127.0.0.1:{API_PORT}"
    env = dict(os.environ, DEVOPS_API_URL=url)
    children = []
    try:
        api = subprocess.Popen(
            _module(
                "uvicorn",
                "api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(API_PORT),
            )
        )
        children.append(api)
        with httpx.Client(trust_env=False, timeout=2) as client:
            for _ in range(120):
                if api.poll() is not None:
                    raise SystemExit(
                        "API startup failed. Check the console and API_PORT."
                    )
                try:
                    if client.get(url + "/health").is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            else:
                raise SystemExit("The API did not become ready in time.")
        ui = subprocess.Popen(
            _module(
                "streamlit",
                "run",
                str(Path("llm") / "ui" / "app.py"),
                "--server.address",
                "127.0.0.1",
                "--browser.gatherUsageStats",
                "false",
            ),
            env=env,
        )
        children.append(ui)
        while all(p.poll() is None for p in children):
            time.sleep(0.5)
        if any(p.returncode for p in children):
            raise SystemExit("A service stopped unexpectedly. Check the console.")
    except KeyboardInterrupt:
        pass
    finally:
        for process in reversed(children):
            _stop(process)


if __name__ == "__main__":
    main()
