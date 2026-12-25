import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path

import faiss
import numpy as np
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.graph.builder import build_graph
from app.graph.nodes import extract
from app.graph.nodes.verify_citations import normalize, run as verify_citations
from app.main import app
from app.services.search import BM25Search
from app.services.qdrant_migration import iter_qdrant_point_batches
from app.services.vector_index import build_faiss_index, load_faiss_index
from app.services.sources.production import ProductionSource
from app.services.sources.test import TestSource, _load_search


class BM25SearchTests(unittest.TestCase):
    def setUp(self):
        self.papers = [
            {
                "arxiv_id": "2501.00001",
                "title": "Unrelated title",
                "abstract": "An unrelated abstract.",
                "published": "2025-03-10",
                "categories": ["cs.CL"],
            },
            {
                "arxiv_id": "2501.00002",
                "title": "Another paper",
                "abstract": "Different topic.",
                "published": "2024-03-10",
                "categories": ["cs.AI"],
            },
        ]
        self.chunks = [
            {
                "arxiv_id": "2501.00001",
                "chunk_id": "2501.00001#S2.p1",
                "url": "https://arxiv.org/html/2501.00001#S2.p1",
                "text": "A rare benchmark improves retrieval quality.",
            },
            {
                "arxiv_id": "2501.00002",
                "chunk_id": "2501.00002#S2.p1",
                "url": "https://arxiv.org/html/2501.00002#S2.p1",
                "text": "A rare benchmark improves retrieval quality.",
            },
        ]

    def test_qdrant_batches_preserve_faiss_ids_vectors_and_chunk_payload(self):
        vectors = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
        index = faiss.IndexFlatIP(2)
        index.add(vectors)
        chunks = [
            {"chunk_id": f"chunk-{position}", "text": f"text {position}"}
            for position in range(3)
        ]

        batches = list(iter_qdrant_point_batches(index, chunks, batch_size=2))

        self.assertEqual(
            [[point["id"] for point in batch] for batch in batches], [[0, 1], [2]]
        )
        self.assertEqual(
            batches[1][0]["payload"], {"chunk_id": "chunk-2", "text": "text 2"}
        )
        np.testing.assert_allclose(batches[0][1]["vector"], vectors[1])

    def test_search_matches_body_and_applies_paper_filters(self):
        search = BM25Search(self.papers, self.chunks)

        papers, chunks = search.search(
            "rare benchmark",
            period={"from": "2025-01-01", "to": "2025-12-31"},
            categories=["cs.CL"],
        )

        self.assertEqual([paper["arxiv_id"] for paper in papers], ["2501.00001"])
        self.assertEqual([chunk["arxiv_id"] for chunk in chunks], ["2501.00001"])
        self.assertIn("#S2.p1", chunks[0]["url"])

    def test_hybrid_search_includes_dense_match_without_shared_terms(self):
        class FakeEmbedding:
            def query_embed(self, query):
                self.query = query
                return [np.asarray([1.0, 0.0], dtype=np.float32)]

        vectors = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        faiss.normalize_L2(vectors)
        dense_index = faiss.IndexFlatIP(2)
        dense_index.add(vectors)
        chunks = [
            {
                "arxiv_id": "2501.00001",
                "chunk_id": "lexical",
                "text": "rareword lexical evidence",
            },
            {
                "arxiv_id": "2501.00002",
                "chunk_id": "semantic",
                "text": "semantic evidence without the query term",
            },
        ]
        papers = [
            {"arxiv_id": chunk["arxiv_id"], "published": "2025-01-01"}
            for chunk in chunks
        ]
        embed_model = FakeEmbedding()
        search = BM25Search(
            papers,
            chunks,
            faiss_index=dense_index,
            indexed_chunk_ids=["lexical", "semantic"],
            embed_model=embed_model,
            candidate_k=1,
        )
        _, results = search.search("rareword", top_k=2, max_papers=2)

        self.assertEqual(
            {chunk["chunk_id"] for chunk in results}, {"lexical", "semantic"}
        )
        self.assertEqual(embed_model.query, "rareword")

    def test_faiss_manifest_rejects_reordered_chunks(self):
        class FakeEmbedding:
            def embed(self, texts, batch_size, parallel):
                self.batch_size = batch_size
                self.parallel = parallel
                return [
                    [1.0, 0.0] if text == "first text" else [0.0, 1.0] for text in texts
                ]

        chunks = [
            {"arxiv_id": "2501.00001", "chunk_id": "first", "text": "first text"},
            {"arxiv_id": "2501.00002", "chunk_id": "second", "text": "second text"},
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "chunks.faiss"
            manifest_path = Path(temporary_directory) / "chunks.faiss.json"
            embed_model = FakeEmbedding()
            count, dimension = build_faiss_index(
                chunks,
                embed_model,
                index_path,
                manifest_path,
                "test-model",
                batch_size=1,
                parallel=None,
            )

            index = load_faiss_index(chunks, index_path, manifest_path, "test-model")
            with self.assertRaisesRegex(ValueError, "chunk order"):
                load_faiss_index(
                    list(reversed(chunks)),
                    index_path,
                    manifest_path,
                    "test-model",
                )

        self.assertEqual((count, dimension), (2, 2))
        self.assertEqual(index.ntotal, 2)
        self.assertEqual(embed_model.batch_size, 1)
        self.assertIsNone(embed_model.parallel)

    def test_graph_returns_grounded_sources_without_llm_credentials(self):
        search = BM25Search(self.papers, self.chunks)
        initial_state = {
            "user_query": "rare benchmark",
            "mode": "test",
            "period": {"from": "2025-01-01", "to": "2025-12-31"},
            "categories": ["cs.CL"],
            "search_query_en": "",
            "retrieved_papers": [],
            "retrieved_chunks": [],
            "sources_searched": 0,
            "answer": "",
            "review": "",
            "claims": [],
            "table": [],
            "citations": [],
            "unverified_flags": [],
        }

        test_source = TestSource(
            papers_path=None,
            chunks_path=None,
            search_index=search,
        )
        with (
            patch.object(search, "search", wraps=search.search) as search_call,
            patch("app.graph.nodes.retrieve.get_source", return_value=test_source),
            patch("app.graph.nodes.query_parse.llm_is_configured", return_value=False),
            patch("app.graph.nodes.answer.llm_is_configured", return_value=False),
            patch("app.graph.nodes.extract.llm_is_configured", return_value=False),
        ):
            result = build_graph().invoke(initial_state)

        search_call.assert_called_once()
        self.assertIn("настроить NEURALDEEP_API_KEY", result["answer"])
        self.assertEqual(result["citations"][0]["url"], self.chunks[0]["url"])
        self.assertEqual(result["table"], [])
        self.assertTrue(result["unverified_flags"])
        self.assertEqual(result["sources_searched"], 1)
        self.assertTrue(
            any("DENSE_UNAVAILABLE" in flag for flag in result["unverified_flags"])
        )
        self.assertTrue(result["degraded"])
        self.assertEqual(result["retrieved_papers"][0]["arxiv_id"], "2501.00001")

    def test_load_search_falls_back_to_bm25_when_dense_index_is_unavailable(self):
        chunks = [
            {
                "arxiv_id": "2501.00001",
                "chunk_id": "chunk-1",
                "text": "rare benchmark evidence",
            }
        ]
        papers = [{"arxiv_id": "2501.00001", "published": "2025-01-01"}]

        for error in (FileNotFoundError("missing"), ValueError("mismatch")):
            with (
                self.subTest(error=type(error).__name__),
                patch("app.services.sources.test.load_chunks", return_value=chunks),
                patch("app.services.sources.test.load_papers", return_value=papers),
                patch("app.services.sources.test.load_faiss_index", side_effect=error),
                patch("app.services.sources.test.TextEmbedding") as embedding,
            ):
                index = _load_search(
                    "papers-" + type(error).__name__,
                    "chunks-" + type(error).__name__,
                    "index-" + type(error).__name__,
                    "manifest-" + type(error).__name__,
                    "test-model",
                    1,
                )

            self.assertFalse(index.dense_available)
            self.assertIsNone(index.faiss_index)
            self.assertIsNone(index.embed_model)
            self.assertEqual(index.search("rare benchmark")[0], papers)
            embedding.assert_not_called()

    def test_production_source_returns_stub_papers_and_chunks(self):
        source = ProductionSource(stub_count=10)
        papers = source.search("RAG", None, ["cs.CL"], max_papers=20, top_k=10)
        chunks = source.get_chunks(
            [paper["arxiv_id"] for paper in papers],
            "RAG",
            None,
            ["cs.CL"],
            max_papers=20,
            top_k=10,
        )

        self.assertEqual(len(papers), 10)
        self.assertEqual(len(chunks), 10)
        self.assertEqual(papers[0]["source"], "stub")
        self.assertIn("arxiv_id", papers[0])
        self.assertIn("abstract", papers[0])
        self.assertIn("url", papers[0])
        self.assertEqual(chunks[0]["arxiv_id"], papers[0]["arxiv_id"])
        self.assertIn("text", chunks[0])
        self.assertIn("url", chunks[0])

    def test_graph_production_mode_uses_stub_source_through_collect(self):
        state = {
            "user_query": "RAG",
            "mode": "production",
            "period": None,
            "categories": None,
            "search_query_en": "RAG",
            "retrieved_papers": [],
            "retrieved_chunks": [],
            "sources_searched": 0,
            "answer": "",
            "review": "",
            "claims": [],
            "table": [],
            "citations": [],
            "unverified_flags": [],
        }

        with (
            patch("app.graph.nodes.query_parse.llm_is_configured", return_value=False),
            patch("app.graph.nodes.answer.llm_is_configured", return_value=False),
            patch("app.graph.nodes.extract.llm_is_configured", return_value=False),
        ):
            result = build_graph().invoke(state)

        self.assertEqual(result["mode"], "production")
        self.assertEqual(result["sources_searched"], 10)
        self.assertEqual(len(result["retrieved_papers"]), 10)
        self.assertEqual(len(result["retrieved_chunks"]), 10)
        self.assertTrue(
            all(paper["source"] == "stub" for paper in result["retrieved_papers"])
        )

    def test_query_api_returns_mode_and_sources_searched(self):
        result = {
            "answer": "Stub-mode answer",
            "review": "",
            "table": [],
            "citations": [],
            "unverified_flags": [],
            "sources_searched": 10,
            "retrieved_papers": [{"arxiv_id": "2501.00001", "title": "Found"}],
            "claims": [
                {
                    "claim_text": "Verified claim",
                    "evidence_quote": "Evidence",
                    "citation_indices": [1],
                    "verified": True,
                }
            ],
            "table": [
                {
                    "arxiv_id": "2501.00001",
                    "method": "BM25",
                    "field_verification": {"method": True},
                }
            ],
            "degraded": True,
            "error_code": "LLM_UNAVAILABLE",
        }

        with patch("app.main.graph.stream", return_value=iter([result])):
            response = TestClient(app).post(
                "/query",
                json={"question": "RAG", "mode": "production"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["mode"], "production")
        self.assertEqual(response.json()["sources_searched"], 10)
        self.assertEqual(response.json()["papers"], result["retrieved_papers"])
        self.assertTrue(response.json()["degraded"])
        self.assertEqual(response.json()["error_code"], "LLM_UNAVAILABLE")
        self.assertTrue(response.json()["claims"][0]["verified"])
        self.assertTrue(response.json()["table"][0]["field_verification"]["method"])

    def test_query_stream_emits_state_and_final_response(self):
        state = {
            "answer": "Streaming answer",
            "progress": "Ищем статьи",
            "retrieved_papers": [{"arxiv_id": "2501.00001", "title": "Found"}],
            "sources_searched": 1,
        }

        with patch("app.main.graph.stream", return_value=iter([state])):
            response = TestClient(app).post("/query/stream", json={"question": "RAG"})

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertIn("event: state", response.text)
        self.assertIn('"progress": "Ищем статьи"', response.text)
        self.assertIn('"answer": "Streaming answer"', response.text)
        self.assertIn("event: done", response.text)

    def test_query_stream_returns_last_state_on_external_deadline(self):
        import time
        from types import SimpleNamespace

        papers = [{"arxiv_id": "2501.00001", "title": "Found"}]

        def slow_graph(state, stream_mode):
            self.assertEqual(stream_mode, "values")
            yield {**state, "retrieved_papers": papers, "progress": "Ищем статьи"}
            time.sleep(0.05)

        with (
            patch(
                "app.main.settings",
                SimpleNamespace(query_deadline_seconds=0.005),
            ),
            patch("app.main.OUTER_DEADLINE_GRACE_SECONDS", 0.0),
            patch("app.main.graph.stream", side_effect=slow_graph),
        ):
            response = TestClient(app).post("/query/stream", json={"question": "RAG"})

        self.assertEqual(response.status_code, 200)
        self.assertIn('"papers": [{"arxiv_id": "2501.00001"', response.text)
        self.assertIn('"degraded": true', response.text)
        self.assertIn('"error_code": "QUERY_TIMEOUT"', response.text)
        self.assertIn("event: done", response.text)

    def test_external_query_deadline_returns_last_available_state(self):
        import time
        from types import SimpleNamespace

        papers = [{"arxiv_id": "2501.00001", "title": "Found"}]
        citations = [{"index": 1, "arxiv_id": "2501.00001", "text": "Evidence"}]

        def slow_graph(state, stream_mode):
            self.assertEqual(stream_mode, "values")
            yield {
                **state,
                "retrieved_papers": papers,
                "retrieved_chunks": [{"arxiv_id": "2501.00001", "text": "Evidence"}],
                "citations": citations,
            }
            time.sleep(0.05)

        with (
            patch(
                "app.main.settings",
                SimpleNamespace(query_deadline_seconds=0.005),
            ),
            patch("app.main.OUTER_DEADLINE_GRACE_SECONDS", 0.0),
            patch("app.main.graph.stream", side_effect=slow_graph),
        ):
            response = TestClient(app).post("/query", json={"question": "RAG"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["papers"], papers)
        self.assertEqual(response.json()["citations"], citations)
        self.assertTrue(response.json()["degraded"])
        self.assertEqual(response.json()["error_code"], "QUERY_TIMEOUT")

    def test_invalid_query_uses_unified_error_response(self):
        response = TestClient(app).post("/query", json={"question": ""})

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "INVALID_REQUEST")
        self.assertIn("message", response.json()["error"])
        self.assertIn("retryable", response.json()["error"])

    def test_cors_preflight_allows_frontend_development_origins(self):
        client = TestClient(app)
        for origin in (
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
        ):
            response = client.options(
                "/query",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                },
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["access-control-allow-origin"], origin)

    def test_verifier_normalizes_quotes_spacing_and_dashes(self):
        state = {
            "retrieved_chunks": [
                {
                    "text": "The RAG\u2011based method uses the \u201cQASPER\u201d dataset with F1 score."
                }
            ],
            "citations": [{"index": 1, "url": "https://example.test/paper#p1"}],
            "claims": [
                {
                    "claim_text": "Метод использует QASPER.",
                    "evidence_quote": 'The RAG-based method uses the "QASPER" dataset with F1 score.',
                    "citation_indices": [1],
                },
                {
                    "claim_text": "Несуществующее утверждение.",
                    "evidence_quote": "an absent sentence",
                    "citation_indices": [1],
                },
            ],
            "table": [
                {
                    "arxiv_id": "2501.00001",
                    "method": "RAG-based method",
                    "datasets": ["QASPER"],
                    "metrics": ["accuracy"],
                    "citation_indices": [1],
                }
            ],
            "unverified_flags": [],
        }

        result = verify_citations(state)

        self.assertEqual(
            normalize("RAG\u2011based \n \u201cQASPER\u201d"),
            'rag-based "qasper"',
        )
        self.assertTrue(result["claims"][0]["verified"])
        self.assertFalse(result["claims"][1]["verified"])
        self.assertTrue(result["table"][0]["field_verification"]["method"])
        self.assertFalse(result["table"][0]["field_verification"]["metrics"])
        self.assertFalse(result["table"][0]["verified"])
        self.assertTrue(result["citations"][0]["verified"])
        self.assertEqual(
            result["citations"][0]["verified_fields"], ["datasets", "method"]
        )
        self.assertTrue(result["unverified_flags"])

    def test_extract_uses_structured_table_row(self):
        class FakeChatModel:
            def with_structured_output(self, schema):
                return RunnableLambda(
                    lambda _: schema(
                        task="Retrieval QA",
                        method="BM25",
                        datasets=["QASPER"],
                        metrics=["F1"],
                        result="Improved F1",
                        citation_indices=[1],
                    )
                )

        state = {
            "user_query": "Compare retrieval methods",
            "retrieved_papers": [{"arxiv_id": "2501.00001", "title": "Test paper"}],
            "retrieved_chunks": [
                {
                    "arxiv_id": "2501.00001",
                    "text": "We evaluate BM25 on QASPER using F1.",
                    "url": "https://example.test/paper#p1",
                }
            ],
            "citations": [{"index": 1}],
            "unverified_flags": [],
        }

        with (
            patch("app.graph.nodes.extract.llm_is_configured", return_value=True),
            patch(
                "app.graph.nodes.extract.get_chat_model", return_value=FakeChatModel()
            ),
        ):
            result = extract.run(state)

        self.assertEqual(len(result["table"]), 1)
        self.assertEqual(result["table"][0]["method"], "BM25")
        self.assertEqual(result["table"][0]["datasets"], ["QASPER"])
        self.assertEqual(result["table"][0]["citation_indices"], [1])
        self.assertEqual(result["table"][0]["task"], "Retrieval QA")
        self.assertEqual(result["table"][0]["result"], "Improved F1")

    def test_answer_limits_chunks_and_context(self):
        from app.graph.nodes import answer

        class CapturingChatModel:
            def with_structured_output(self, schema):
                return RunnableLambda(
                    lambda payload: schema(answer="Ответ", review="", claims=[])
                )

        state = {
            "user_query": "RAG",
            "retrieved_chunks": [
                {
                    "arxiv_id": str(index),
                    "text": "x" * 3000,
                    "url": "https://example.test",
                }
                for index in range(20)
            ],
        }
        with (
            patch("app.graph.nodes.answer.llm_is_configured", return_value=True),
            patch(
                "app.graph.nodes.answer.get_chat_model",
                return_value=CapturingChatModel(),
            ),
        ):
            result = answer.run(state)

        self.assertEqual(len(result["citations"]), 8)
        self.assertEqual(result["answer"], "Ответ")

    def test_answer_deadline_skips_llm_and_preserves_citations(self):
        from app.graph.nodes import answer

        papers = [{"arxiv_id": "2501.00001", "title": "Found"}]
        state = {
            "user_query": "RAG",
            "retrieved_papers": papers,
            "retrieved_chunks": [
                {"arxiv_id": "2501.00001", "text": "Evidence", "url": "u"}
            ],
            "deadline_monotonic": 1.0,
            "unverified_flags": [],
        }

        with (
            patch("app.graph.nodes.answer.time.monotonic", return_value=2.0),
            patch("app.graph.nodes.answer.llm_is_configured", return_value=True),
            patch("app.graph.nodes.answer.get_chat_model") as get_chat_model,
        ):
            result = answer.run(state)

        get_chat_model.assert_not_called()
        self.assertEqual(result["retrieved_papers"], papers)
        self.assertEqual(len(result["citations"]), 1)
        self.assertEqual(result["error_code"], "QUERY_TIMEOUT")

    def test_query_parse_deadline_skips_llm(self):
        from app.graph.nodes import query_parse

        state = {
            "user_query": "RAG question",
            "search_query_en": "",
            "deadline_monotonic": 1.0,
            "unverified_flags": [],
        }

        with (
            patch("app.graph.nodes.query_parse.time.monotonic", return_value=2.0),
            patch("app.graph.nodes.query_parse.llm_is_configured", return_value=True),
            patch("app.graph.nodes.query_parse.get_chat_model") as get_chat_model,
        ):
            result = query_parse.run(state)

        get_chat_model.assert_not_called()
        self.assertEqual(result["search_query_en"], state["user_query"])
        self.assertEqual(result["error_code"], "QUERY_TIMEOUT")

    def test_answer_llm_failure_preserves_papers_and_citations(self):
        import httpx
        from openai import APITimeoutError
        from app.graph.nodes import answer

        papers = [{"arxiv_id": "2501.00001", "title": "Found"}]
        state = {
            "user_query": "RAG",
            "retrieved_papers": papers,
            "retrieved_chunks": [
                {"arxiv_id": "2501.00001", "text": "Evidence", "url": "u"}
            ],
            "unverified_flags": [],
        }
        timeout = APITimeoutError(request=httpx.Request("POST", "https://example.test"))

        with (
            patch("app.graph.nodes.answer.llm_is_configured", return_value=True),
            patch("app.graph.nodes.answer.get_chat_model", side_effect=timeout),
        ):
            result = answer.run(state)

        self.assertEqual(result["retrieved_papers"], papers)
        self.assertEqual(len(result["citations"]), 1)
        self.assertTrue(result["degraded"])
        self.assertEqual(result["error_code"], "LLM_TIMEOUT")
        self.assertTrue(result["answer"])


if __name__ == "__main__":
    unittest.main()
