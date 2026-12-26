"""Offline contract tests. The graph, Pydantic validation and index are real."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import faiss
import httpx
import numpy as np
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from agent.graph import run_agent
from agent.model import AgentError, Claim, Draft, Plan, Review, Verdict, decide
from agent.tools import search
from api.main import app, limiter
from retrieval.retriever import retrieve_documents
from retrieval.scopes import label
from vector_store.vector_db import chunk_metadata


def row(i, name, text):
    return {"source": name, "file_path": name, "chunk_id": i, "text": text}


DOC = row(40, "deploy.md", "CI deploys the image to Kubernetes.")
CODE = row(65, "app.py", "def build(): return 'image'")
ISSUE = row(92, "github_issue", "Issue #4: release failed")
PLAN = Plan(tool="search_docs", query="deployment steps")
REVIEW = Review(
    relevant_ids=[1], sufficient=True, next_tool="search_all", next_query=""
)
DRAFT = Draft(claims=[Claim(text="CI deploys to Kubernetes.", ids=[1])])
OK = Verdict(supported=True)


class GraphTests(unittest.TestCase):
    def scenario(self, outputs, batches, **kwargs):
        kwargs.setdefault("max_searches", 3)
        with (
            patch("agent.graph.decide", side_effect=outputs) as model,
            patch("agent.graph.search", side_effect=batches) as tool,
        ):
            result = run_agent("How is the image deployed?", **kwargs)
        self.assertEqual(model.call_count, len(outputs))
        return result, tool

    def test_answer_only_cites_used_evidence(self):
        result, _ = self.scenario([PLAN, REVIEW, DRAFT, OK], [[DOC, CODE]])
        self.assertEqual(result["outcome"], "answered")
        self.assertEqual(
            result["sources"], [{"id": 1, "chunk_id": 40, "source": "deploy.md"}]
        )
        self.assertEqual(result["answer"], "CI deploys to Kubernetes. [1]")
        self.assertEqual(
            [e["step"] for e in result["trace"]],
            ["plan", "search", "grade", "draft", "verify"],
        )
        self.assertNotIn("deployment steps", json.dumps(result["trace"]))

    def test_targeted_rewrite_preserves_first_source(self):
        partial = Review(
            relevant_ids=[1],
            sufficient=False,
            next_tool="search_code",
            next_query="build() implementation",
        )
        both = Review(
            relevant_ids=[1, 2], sufficient=True, next_tool="search_all", next_query=""
        )
        draft = Draft(
            claims=[
                Claim(text="build returns image.", ids=[2, 2]),
                Claim(text="CI deploys the image.", ids=[1, 2]),
            ]
        )
        result, tool = self.scenario([PLAN, partial, both, draft, OK], [[DOC], [CODE]])
        self.assertEqual(tool.call_args.args, ("search_code", "build() implementation"))
        self.assertEqual([s["chunk_id"] for s in result["sources"]], [65, 40])
        self.assertIn("[2] [1]", result["answer"])
        self.assertIn("rewrite", [e["step"] for e in result["trace"]])

    def test_empty_scope_broadens_to_all(self):
        result, tool = self.scenario([PLAN, REVIEW, DRAFT, OK], [[], [DOC]])
        self.assertEqual(tool.call_args.args[0], "search_all")
        self.assertEqual(result["outcome"], "answered")

    def test_repeat_search_stops(self):
        first = Plan(tool="search_all", query="How is the image deployed?")
        repeat = Review(
            relevant_ids=[],
            sufficient=False,
            next_tool="search_all",
            next_query=" HOW IS THE IMAGE DEPLOYED? ",
        )
        result, tool = self.scenario([first, repeat], [[DOC]])
        self.assertEqual(tool.call_count, 1)
        self.assertEqual(result["outcome"], "insufficient_evidence")

    def test_exhausted_budget_no_unsupported_answer(self):
        reviews = [
            Review(
                relevant_ids=[],
                sufficient=False,
                next_tool="search_issues",
                next_query=f"retry {i}",
            )
            for i in range(5)
        ]
        result, tool = self.scenario(
            [PLAN, *reviews],
            [[{**ISSUE, "chunk_id": i}] for i in range(5)],
            max_searches=5,
        )
        self.assertEqual(tool.call_count, 5)
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["trace"][-1]["step"], "abstain")

    def test_identical_evidence_is_not_graded_twice(self):
        retry = Review(
            relevant_ids=[1],
            sufficient=False,
            next_tool="search_all",
            next_query="How is the image deployed?",
        )
        result, tool = self.scenario([PLAN, retry], [[DOC], [DOC]])
        self.assertEqual(tool.call_count, 2)
        self.assertEqual(result["outcome"], "insufficient_evidence")

    def test_unavailable_evidence_abstains(self):
        result, tool = self.scenario([PLAN], [[]], max_searches=1)
        self.assertEqual(tool.call_count, 1)
        self.assertEqual(result["sources"], [])

    def test_invalid_selection_does_not_enter_draft(self):
        bad = REVIEW.model_copy(update={"relevant_ids": [0, 500]})
        result, _ = self.scenario([PLAN, bad], [[DOC]], max_searches=1)
        self.assertEqual(result["outcome"], "insufficient_evidence")

    def test_unsupported_citations_rejected(self):
        for bad in [
            Draft(claims=[Claim(text="Fake", ids=[9])]),
            Draft(claims=[Claim(text="Fake [42]", ids=[1])]),
            Draft(claims=[]),
        ]:
            result, _ = self.scenario([PLAN, REVIEW, bad], [[DOC]])
            self.assertNotIn("Fake", result["answer"])
            self.assertEqual(result["sources"], [])

    def test_revision_then_pass(self):
        bad = Draft(claims=[Claim(text="Unsupported claim.", ids=[1])])
        result, _ = self.scenario(
            [PLAN, REVIEW, bad, Verdict(supported=False), DRAFT, OK], [[DOC]]
        )
        self.assertEqual(result["answer"], "CI deploys to Kubernetes. [1]")

    def test_revision_budget(self):
        result, _ = self.scenario(
            [
                PLAN,
                REVIEW,
                DRAFT,
                Verdict(supported=False),
                DRAFT,
                Verdict(supported=False),
            ],
            [[DOC]],
        )
        self.assertEqual(result["outcome"], "insufficient_evidence")
        self.assertNotIn("Kubernetes", result["answer"])

    def test_isolation_under_concurrency(self):
        def fake_decide(schema, task, data, deadline):
            if schema is Plan:
                return Plan(tool="search_all", query=data["question"])
            if schema is Draft:
                return Draft(claims=[Claim(text=data["evidence"][0]["text"], ids=[1])])
            return REVIEW if schema is Review else OK

        with (
            patch("agent.graph.decide", side_effect=fake_decide),
            patch("agent.graph.search", side_effect=lambda t, q: [row(1, q, q)]),
            ThreadPoolExecutor(max_workers=3) as pool,
        ):
            outputs = list(pool.map(run_agent, ["alpha", "beta", "gamma"]))
        self.assertEqual(
            [r["answer"] for r in outputs], ["alpha [1]", "beta [1]", "gamma [1]"]
        )

    def test_bounds(self):
        for q, n in [("", 1), ("test", 0), ("test", 6), ("a" * 4001, 2)]:
            with self.assertRaises(ValueError):
                run_agent(q, max_searches=n)


class ToolTests(unittest.TestCase):
    def test_metadata_compatibility(self):
        doc = Document(
            page_content="x",
            metadata={
                "source": "github_docs",
                "filename": "guide/api.md",
                "chunk_index": 2,
                "repo": "acme",
            },
        )
        self.assertEqual(label(chunk_metadata(doc)), "acme/guide/api.md · chunk 3")
        self.assertEqual(label({"source": r"C:\Users\me\runbook.md"}), "runbook.md")
        self.assertEqual(label({"source": "/private/docs/runbook.md"}), "runbook.md")

    def test_filtered_faiss_and_bm25(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            docs = [row(i, "manual.md", "shared docs") for i in range(40)]
            docs += [
                row(40, "app.py", "shared code"),
                row(41, "github_pr", "shared PR"),
            ]
            for doc in docs:
                doc.pop("chunk_id")
            (path / "index_metadata.json").write_text(
                json.dumps(docs), encoding="utf-8"
            )
            db = faiss.IndexFlatL2(2)
            db.add(np.arange(84, dtype=np.float32).reshape(42, 2))
            faiss.write_index(db, str(path / "index.faiss"))
            with (
                patch(
                    "agent.tools.retrieve_documents",
                    partial(retrieve_documents, mode="hybrid"),
                ),
                patch("retrieval.retriever.embed_query", return_value=np.zeros(2)),
                patch(
                    "retrieval.retriever.rerank_documents",
                    side_effect=lambda q, d, top_k: d[:top_k],
                ),
            ):
                for tool, expected in [
                    ("search_code", 40),
                    ("search_issues", 41),
                    ("search_docs", 0),
                ]:
                    hit = search(tool, "shared", index_dir=path)[0]
                    self.assertEqual(hit["chunk_id"], expected)
                    self.assertEqual(hit["dense_rank"], 1)
                    self.assertEqual(hit["bm25_rank"], 1)

    def test_no_arbitrary_tool_dispatch(self):
        with self.assertRaises(ValueError):
            search("read_file", "anything")

    def test_missing_index(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaises(AgentError) as caught,
        ):
            search("search_all", "query", index_dir=Path(directory))
        self.assertEqual(caught.exception.status, 503)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.auth = patch("api.auth._DEV_MODE", True)
        self.auth.start()
        self.addCleanup(self.auth.stop)
        self.addCleanup(self.client.close)
        rate_limit = patch.object(limiter, "enabled", False)
        rate_limit.start()
        self.addCleanup(rate_limit.stop)

    def test_agentic_endpoint_with_structured_ollama_responses(self):
        responses = [
            httpx.Response(
                200,
                request=httpx.Request("POST", "http://localhost"),
                json={"message": {"content": item.model_dump_json()}},
            )
            for item in (PLAN, REVIEW, DRAFT, OK)
        ]
        with (
            patch("agent.model.httpx.post", side_effect=responses) as chat,
            patch("agent.graph.search", return_value=[DOC]),
        ):
            r = self.client.post(
                "/ask",
                json={
                    "question": "Deploy?",
                    "pipeline": "agentic",
                    "include_trace": True,
                },
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["outcome"], "answered")
        self.assertEqual(r.json()["sources"][0]["source"], "deploy.md")
        self.assertEqual(r.json()["trace"][-1]["step"], "verify")
        self.assertEqual(chat.call_count, 4)
        self.assertIn("format", chat.call_args.kwargs["json"])

    def test_private_trace_and_legacy_contract(self):
        with patch("api.main.generate_answer", return_value="ok"):
            r = self.client.post("/ask", json={"question": "Classic?"})
            self.assertEqual(r.json(), {"question": "Classic?", "answer": "ok"})
        with patch(
            "api.main.run_agent",
            return_value={
                "outcome": "insufficient_evidence",
                "sources": [],
                "trace": [],
                "answer": "unknown",
            },
        ):
            r = self.client.post(
                "/ask", json={"question": "test", "pipeline": "agentic"}
            )
        self.assertNotIn("trace", r.json())

    def test_auth_and_input_validation(self):
        with patch("api.auth._DEV_MODE", False), patch("api.main.run_agent") as agent:
            r = self.client.post(
                "/ask", json={"question": "test", "pipeline": "agentic"}
            )
            self.assertEqual(r.status_code, 401)
            agent.assert_not_called()
        for payload in ({"question": " "}, {"question": "test", "pipeline": "bad"}):
            self.assertEqual(self.client.post("/ask", json=payload).status_code, 422)

    def test_invalid_model_output_and_transport(self):
        fake = httpx.Response(
            200,
            json={"message": {"content": '{"tool":"execute"}'}},
            request=httpx.Request("POST", "http://localhost"),
        )
        for value, expected in [
            (fake, 502),
            (httpx.ConnectError("private path"), 503),
            (httpx.ReadTimeout("private path"), 504),
        ]:
            with patch("agent.model.httpx.post", side_effect=[value]):
                response = self.client.post(
                    "/ask", json={"question": "hi", "pipeline": "agentic"}
                )
                self.assertEqual(response.status_code, expected)
                self.assertNotIn("private path", response.text)
                self.assertNotIn("execute", response.text)

    def test_transient_ollama_error_recovers_once(self):
        req = httpx.Request("POST", "http://localhost")
        failure = httpx.Response(500, request=req)
        success = httpx.Response(
            200, request=req, json={"message": {"content": PLAN.model_dump_json()}}
        )
        with patch("agent.model.httpx.post", side_effect=[failure, success]) as chat:
            self.assertEqual(decide(Plan, "question", {}, monotonic() + 5), PLAN)
            self.assertEqual(chat.call_count, 2)

    def test_persistent_ollama_server_error_is_bounded(self):
        req = httpx.Request("POST", "http://localhost")
        with (
            patch(
                "agent.model.httpx.post", return_value=httpx.Response(500, request=req)
            ) as chat,
            self.assertRaises(AgentError) as error,
        ):
            decide(Plan, "question", {}, monotonic() + 5)
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(error.exception.status, 502)

    def test_deadline(self):
        with (
            patch("agent.model.httpx.post") as post,
            self.assertRaises(AgentError) as caught,
        ):
            decide(Plan, "question", {}, monotonic() - 1)
        post.assert_not_called()
        self.assertEqual(caught.exception.status, 504)


if __name__ == "__main__":
    unittest.main()
