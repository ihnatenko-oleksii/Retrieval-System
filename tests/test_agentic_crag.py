"""Unit tests for Phase 4 Bounded Agentic / Corrective RAG (CRAG)."""

from __future__ import annotations

import httpx

from app.generation.llm_client import LLMClient
from app.retrieval.agentic import AgenticCRAGRetriever, classify_query, heuristic_decompose
from tests.conftest import make_meta


class FakeRetriever:
    def __init__(self, responses: dict[str, list[tuple[str, dict, float]]]):
        self.responses = responses
        self.calls: list[str] = []

    def retrieve(self, query: str, top_k: int = 5, config=None):
        self.calls.append(query)
        for key, value in self.responses.items():
            if key.casefold() in query.casefold():
                return value[:top_k]
        return []


class TestClassificationAndDecomposition:
    def test_simple_query_stays_single_shot(self):
        c = classify_query("How does pathlib.Path.resolve work?")
        assert c.complexity == "simple"
        assert c.reasons == []

    def test_multi_hop_comparison_and_multiple_questions_detected(self):
        c1 = classify_query("Compare asyncio.gather vs asyncio.TaskGroup for error handling")
        assert c1.complexity == "multi_hop"
        assert "comparison" in c1.reasons

        c2 = classify_query("How does sqlite3 handle WAL mode? What about threading check_same_thread?")
        assert c2.complexity == "multi_hop"
        assert "multiple_questions" in c2.reasons

    def test_heuristic_decompose_splits_comparison_queries(self):
        subs = heuristic_decompose("Compare heapq and bisect modules in Python")
        assert len(subs) == 2
        assert "heapq" in subs[0].lower()
        assert "bisect" in subs[1].lower()


class TestAgenticCRAGOrchestrator:
    def test_simple_sufficient_query_does_single_retrieval_without_refinement(self):
        retriever = FakeRetriever(
            {
                "pathlib": [
                    ("pathlib.Path.resolve makes a path absolute and resolves symlinks.", make_meta("pathlib.md", 0), 0.85)
                ]
            }
        )
        agentic = AgenticCRAGRetriever(retriever, max_refinements=2)
        res = agentic.retrieve("How does pathlib Path resolve symlinks?", top_k=3)

        assert res.complexity == "simple"
        assert res.abstain is False
        assert res.refinements_used == 0
        assert len(retriever.calls) == 1
        assert res.final_grade.label == "sufficient"
        assert [s.stage for s in res.stages] == ["classify", "initial_retrieve", "grade_initial"]

    def test_multi_hop_decomposes_and_fuses_parallel_sub_queries(self):
        retriever = FakeRetriever(
            {
                "heapq": [("heapq implements a binary min-heap priority queue.", make_meta("heapq.md", 0), 0.8)],
                "bisect": [("bisect maintains a list in sorted order via binary search.", make_meta("bisect.md", 0), 0.8)],
            }
        )
        agentic = AgenticCRAGRetriever(retriever, max_refinements=1, min_sufficient_score=0.01)
        res = agentic.retrieve("Compare heapq and bisect in Python", top_k=4)

        assert res.complexity == "multi_hop"
        assert len(res.sub_queries) == 2
        assert len(res.results) == 2
        sources = {meta["file_path"] for _, meta, _ in res.results}
        assert sources == {"heapq.md", "bisect.md"}
        assert res.abstain is False

    def test_corrective_refinement_recovers_missing_evidence(self):
        class TwoStepRetriever:
            def __init__(self):
                self.calls: list[str] = []

            def retrieve(self, query: str, top_k: int = 5, config=None):
                self.calls.append(query)
                if len(self.calls) == 1:
                    return [("socket module provides low-level networking interface.", make_meta("socket.md", 1), 0.25)]
                return [
                    (
                        "socket.settimeout configures blocking socket timeout settings in seconds.",
                        make_meta("socket.md", 0),
                        0.9,
                    )
                ]

        retriever = TwoStepRetriever()
        agentic = AgenticCRAGRetriever(
            retriever,
            max_refinements=2,
            min_sufficient_score=0.01,
            min_sufficient_coverage=0.5,
            min_ambiguous_coverage=0.1,
        )
        res = agentic.retrieve("How do blocking socket timeout settings work?", top_k=3)

        assert res.refinements_used >= 1
        assert res.abstain is False
        assert any("settimeout" in content for content, _, _ in res.results)

    def test_unanswerable_query_triggers_clean_abstention_within_bound(self):
        retriever = FakeRetriever({})
        agentic = AgenticCRAGRetriever(retriever, max_refinements=2)
        res = agentic.retrieve("What is the Mars colonial tax rate in 2099?", top_k=3)

        assert res.abstain is True
        assert res.abstention_reason is not None
        assert res.refinements_used <= 2
        trace = res.to_trace_dict()
        assert trace["abstain"] is True
        assert trace["total_latency_ms"] >= 0.0

    def test_llm_decomposition_and_grading_work_with_mock_client(self, tmp_path):
        responses = [
            '["asyncio gather behavior", "asyncio TaskGroup behavior"]',
            '{"grade": "sufficient", "missing_info": ""}',
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            text = responses.pop(0)
            return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

        client = LLMClient(
            provider="openrouter",
            model="test-model",
            api_key="sk-test",
            cache_dir=tmp_path,
            cache_enabled=False,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        retriever = FakeRetriever(
            {
                "gather": [("asyncio.gather runs awaitables concurrently.", make_meta("a.md", 0), 0.9)],
                "taskgroup": [("asyncio.TaskGroup provides structured concurrency.", make_meta("b.md", 0), 0.9)],
            }
        )
        agentic = AgenticCRAGRetriever(
            retriever,
            llm_client=client,
            use_llm_decomposition=True,
            use_llm_grader=True,
        )
        res = agentic.retrieve("Compare asyncio.gather vs asyncio.TaskGroup", top_k=4)

        assert res.sub_queries == ["asyncio gather behavior", "asyncio TaskGroup behavior"]
        assert res.final_grade.label == "sufficient"
        assert res.final_grade.reason == "llm_crag_grader"
        assert res.abstain is False
