"""Offline, deterministic retrieval tests: real FAISS/BM25, mocked AI models."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from retrieval.bm25_retriever import BM25Retriever, tokenize
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import rerank_documents
from retrieval import retriever
from vector_store.vector_db import load_vector_store, search_loaded


def make_doc(text, source):
    return {"text": text, "source": source, "file_path": source}


def write_index(path, docs, vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(path / "index.faiss"))
    (path / "index_metadata.json").write_text(json.dumps(docs), encoding="utf-8")
    return index


class BM25Tests(unittest.TestCase):
    def test_technical_tokens(self):
        tokens = tokenize("CrashLoopBackOff HTTP_404 docker-compose.yml --dry-run")
        for expected in (
            "crashloopbackoff", "crash", "loop", "back", "off",
            "http_404", "404", "docker-compose.yml", "--dry-run", "dry", "run",
        ):
            self.assertIn(expected, tokens)

    def test_exact_identifier_and_no_match(self):
        docs = [
            make_doc("General information about clusters", "overview.md"),
            make_doc("Troubleshoot CrashLoopBackOff", "troubleshooting.md"),
            make_doc("Configure a network", "network.md"),
        ]
        bm25 = BM25Retriever(docs)
        result = bm25.search("CrashLoopBackOff", top_k=10)
        self.assertEqual([doc["chunk_id"] for doc in result], [1])
        self.assertEqual(result[0]["file_path"], "troubleshooting.md")
        self.assertEqual(bm25.search("zzzzunknown"), [])

    def test_empty_index_and_blank_query(self):
        self.assertEqual(BM25Retriever([]).search("anything"), [])
        self.assertEqual(BM25Retriever([make_doc("!", "!")]).search("anything"), [])
        self.assertEqual(BM25Retriever([make_doc("one term", "a")]).search(""), [])

    def test_zero_idf_matching_documents_are_kept(self):
        docs = [make_doc("shared", "a"), make_doc("shared", "b")]
        self.assertEqual(len(BM25Retriever(docs).search("shared")), 2)


class FusionTests(unittest.TestCase):
    def test_overlap_boost_and_metadata(self):
        dense = [
            {"chunk_id": 0, "text": "a", "dense_distance": 0.0},
            {"chunk_id": 1, "text": "b", "dense_distance": 4.0},
        ]
        sparse = [
            {"chunk_id": 2, "text": "c", "bm25_score": 100.0},
            {"chunk_id": 1, "text": "b", "bm25_score": 2.0},
        ]
        output = reciprocal_rank_fusion(dense, sparse, k=60)
        self.assertEqual(output[0]["chunk_id"], 1)
        self.assertAlmostEqual(output[0]["rrf_score"], 2 / 62)
        self.assertEqual(output[0]["dense_rank"], 2)
        self.assertEqual(output[0]["bm25_rank"], 2)
        self.assertEqual(output[0]["dense_distance"], 4.0)
        self.assertEqual(output[0]["bm25_score"], 2.0)
        self.assertNotIn("rrf_score", dense[0])

    def test_empty_leg(self):
        docs = [{"chunk_id": 0, "text": "a"}]
        self.assertEqual(reciprocal_rank_fusion([], docs)[0]["chunk_id"], 0)
        self.assertEqual(reciprocal_rank_fusion([], []), [])


class RerankerTests(unittest.TestCase):
    def test_rank_using_full_precision_and_keep_metadata(self):
        docs = [
            {"chunk_id": 0, "text": "a", "source": "a.md", "file_path": "a.md", "rrf_score": 0.02},
            {"chunk_id": 1, "text": "b", "source": "b.md", "file_path": "b.md", "rrf_score": 0.01},
        ]
        with patch("retrieval.reranker._get_model") as get_model:
            get_model.return_value.predict.return_value = [0.50001, 0.50002]
            result = rerank_documents("question", docs, top_k=1)
        self.assertEqual(result[0]["chunk_id"], 1)
        self.assertEqual(result[0]["file_path"], "b.md")
        self.assertEqual(result[0]["rrf_score"], 0.01)
        self.assertEqual(result[0]["score"], 0.50002)
        self.assertNotIn("rerank_score", docs[1])

    def test_empty_and_top_k(self):
        self.assertEqual(rerank_documents("q", [], 8), [])
        docs = [{"text": str(i)} for i in range(12)]
        with patch("retrieval.reranker._get_model") as get_model:
            get_model.return_value.predict.return_value = list(range(12))
            result = rerank_documents("q", docs, top_k=11)
        self.assertEqual(len(result), 11)
        self.assertEqual(result[0]["text"], "11")


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self.tmp.name)
        self.docs = [
            make_doc("Kubernetes overview", "overview.md"),
            make_doc("CrashLoopBackOff diagnostic steps", "errors.md"),
            make_doc("Network routing", "network.md"),
        ]
        self.index = write_index(self.directory, self.docs, [[0, 0], [5, 5], [1, 1]])
        retriever._load_snapshot.cache_clear()
        retriever._load_bm25.cache_clear()

    def tearDown(self):
        retriever._load_snapshot.cache_clear()
        retriever._load_bm25.cache_clear()
        self.tmp.cleanup()

    def query(self, mode, top_k=1):
        with patch("retrieval.retriever.embed_query", return_value=np.array([0, 0])):
            return retriever.retrieve_documents(
                "CrashLoopBackOff", top_k=top_k, mode=mode, index_dir=self.directory
            )

    def test_dense_vs_hybrid(self):
        # The synthetic dense vector ranks the exact identifier last.
        self.assertEqual(self.query("dense")[0]["chunk_id"], 0)
        hybrid = self.query("hybrid")
        self.assertEqual(hybrid[0]["chunk_id"], 1)
        self.assertIn("dense_rank", hybrid[0])
        self.assertIn("bm25_rank", hybrid[0])

    def test_full_pipeline_with_mocked_cross_encoder(self):
        with patch("retrieval.reranker._get_model") as get_model:
            # Predict based on text; use real fusion/pipeline and actual
            # reranker code, without downloading the cross-encoder.
            get_model.return_value.predict.side_effect = (
                lambda pairs, **kwargs: [
                    10.0 if "CrashLoopBackOff" in text else -1.0
                    for _, text in pairs
                ]
            )
            for mode in ("dense_rerank", "hybrid_rerank"):
                result = self.query(mode)
                self.assertEqual(result[0]["chunk_id"], 1)
                self.assertEqual(result[0]["file_path"], "errors.md")
                self.assertEqual(result[0]["rerank_score"], 10.0)
                self.assertIn("File: errors.md", retriever.format_context(result))

    def test_existing_ask_endpoint_contract(self):
        from fastapi.testclient import TestClient
        from api.main import app

        def retrieve_from_fixture(query, top_k):
            return retriever.retrieve_documents(
                query, top_k=top_k, mode="hybrid_rerank",
                index_dir=self.directory,
            )

        with (
            patch("api.auth._DEV_MODE", True),
            patch("llm.llm_client.retrieve_documents", side_effect=retrieve_from_fixture),
            patch("retrieval.retriever.embed_query", return_value=np.array([0, 0])),
            patch("retrieval.reranker._get_model") as get_model,
            patch("llm.llm_client.ollama.Client.chat") as chat,
        ):
            get_model.return_value.predict.side_effect = (
                lambda pairs, **kwargs: [
                    10.0 if "CrashLoopBackOff" in text else -1.0
                    for _, text in pairs
                ]
            )
            chat.return_value = {"message": {"content": "Inspect startup logs."}}
            response = TestClient(app).post(
                "/ask", json={"question": "CrashLoopBackOff"}
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["question"], "CrashLoopBackOff")
            self.assertIn("Inspect startup logs.", response.json()["answer"])
            self.assertIn("errors.md", response.json()["answer"])
            messages = chat.call_args.kwargs["messages"]
            self.assertIn("File: errors.md", messages[0]["content"])

    def test_cache_refresh_after_rebuild(self):
        self.assertEqual(self.query("hybrid")[0]["source"], "errors.md")
        write_index(self.directory, [
            make_doc("CrashLoopBackOff different answer", "new-errors.md"),
            make_doc("general advice", "general.md"),
        ], [[0, 0], [1, 1]])
        self.assertEqual(self.query("hybrid")[0]["source"], "new-errors.md")

    def test_cached_snapshot_and_bm25_reused(self):
        self.query("hybrid")
        before_index = retriever._load_snapshot.cache_info().hits
        before_bm25 = retriever._load_bm25.cache_info().hits
        self.query("hybrid")
        self.assertGreater(retriever._load_snapshot.cache_info().hits, before_index)
        self.assertGreater(retriever._load_bm25.cache_info().hits, before_bm25)

    def test_chunk_alignment_and_distance_direction(self):
        index, metadata = load_vector_store(self.directory)
        result = search_loaded(index, metadata, np.array([0, 0]), top_k=100)
        self.assertEqual([d["chunk_id"] for d in result], [0, 2, 1])
        self.assertGreater(result[0]["score"], result[-1]["score"])
        self.assertEqual(result[-1]["source"], "errors.md")
        (self.directory / "index_metadata.json").write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "out of sync"):
            load_vector_store(self.directory)

    def test_blank_and_invalid_mode(self):
        self.assertEqual(
            retriever.retrieve_documents("  ", index_dir=self.directory), []
        )
        with self.assertRaises(ValueError):
            self.query("invalid")
        self.assertEqual(len(self.query("hybrid", top_k=99)), 3)

    def test_dedup_by_content_and_provenance(self):
        data = [make_doc("Same index text", "same.md")] * 2
        data.append(make_doc("Same index text", "other.md"))
        write_index(self.directory, data, [[0, 0], [1, 1], [2, 2]])
        output = self.query("dense", top_k=3)
        self.assertEqual([doc["source"] for doc in output], ["same.md", "other.md"])


if __name__ == "__main__":
    unittest.main()
