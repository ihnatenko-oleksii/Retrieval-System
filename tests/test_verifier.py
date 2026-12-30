"""Unit tests for confidence-gated abstention and post-generation claim & citation verification."""

from __future__ import annotations

import httpx

from app.generation.generator import Generator
from app.generation.llm_client import LLMClient
from app.generation.verifier import (
    ABSTENTION_RESPONSE,
    AbstentionGate,
    CitationVerifier,
    extract_citations,
    is_abstention_text,
)
from tests.conftest import make_meta


class TestHelpers:
    def test_extract_citations_parses_single_and_grouped_markers(self):
        assert extract_citations("Fact A [1] and Fact B [2, 3][4].") == [1, 2, 3, 4]
        assert extract_citations("No citations here.") == []

    def test_is_abstention_text_detects_standard_refusals(self):
        assert is_abstention_text(ABSTENTION_RESPONSE) is True
        assert is_abstention_text("This is not contained in the provided context.") is True
        assert is_abstention_text("Python's pathlib module represents filesystem paths [1].") is False


class TestAbstentionGate:
    def test_abstains_when_top_score_below_threshold(self):
        gate = AbstentionGate(min_score=0.35)
        chunks = [("unrelated text", make_meta("a.md", 0), 0.12)]
        decision = gate.evaluate("What is asyncio?", chunks)
        assert decision.should_abstain is True
        assert "top_score_below_threshold" in (decision.reason or "")

    def test_abstains_when_lexical_overlap_below_threshold(self):
        gate = AbstentionGate(min_score=0.1, min_lexical_overlap=0.25)
        chunks = [("banana bread baking instructions", make_meta("a.md", 0), 0.85)]
        decision = gate.evaluate("How does asyncio gather cancel tasks?", chunks)
        assert decision.should_abstain is True
        assert "lexical_overlap_below_threshold" in (decision.reason or "")

    def test_passes_when_score_and_overlap_are_sufficient(self):
        gate = AbstentionGate(min_score=0.3, min_lexical_overlap=0.2)
        chunks = [("asyncio.gather runs awaitables concurrently.", make_meta("asyncio.md", 0), 0.82)]
        decision = gate.evaluate("How does asyncio gather run tasks?", chunks)
        assert decision.should_abstain is False


class TestCitationVerifier:
    def test_verifies_grounded_claims_and_valid_citations(self):
        chunks = [
            ("pathlib.Path represents concrete filesystem paths across platforms.", make_meta("pathlib.md", 0), 0.9),
            ("json.dumps serializes Python objects to a JSON formatted string.", make_meta("json.md", 0), 0.8),
        ]
        answer = (
            "The pathlib.Path class represents filesystem paths across platforms [1]. "
            "The json.dumps function serializes Python objects into a JSON string [2]."
        )
        ver = CitationVerifier().verify(answer, chunks)

        assert ver.abstained is False
        assert ver.invalid_citations == []
        assert ver.unsupported_claims == []
        assert ver.faithfulness_score == 1.0
        assert ver.citation_precision == 1.0
        assert ver.citation_recall == 1.0

    def test_flags_invalid_citations_and_unsupported_claims(self):
        chunks = [("sqlite3 provides a DB-API 2.0 interface for SQLite databases.", make_meta("sqlite3.md", 0), 0.9)]
        answer = (
            "sqlite3 provides a DB-API interface for SQLite databases [1]. "
            "It natively supports distributed Raft consensus clusters on Mars [9]."
        )
        ver = CitationVerifier(strip_unsupported=True).verify(answer, chunks)

        assert ver.invalid_citations == [9]
        assert len(ver.unsupported_claims) == 1
        assert ver.faithfulness_score == 0.5
        assert ver.citation_precision == 0.5
        assert "Mars" not in ver.verified_answer
        assert "sqlite3" in ver.verified_answer

    def test_strip_unsupported_abstains_when_all_claims_are_hallucinated(self):
        chunks = [("csv.reader iterates over lines in a CSV file.", make_meta("csv.md", 0), 0.8)]
        answer = "Quantum teleportation requires entangled photons [1]."
        ver = CitationVerifier(strip_unsupported=True).verify(answer, chunks)

        assert ver.abstained is True
        assert ver.abstention_reason == "all_claims_unsupported"
        assert ver.verified_answer == ABSTENTION_RESPONSE

    def test_llm_judge_mode_parses_json_verdict(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"supported": true, "reason": "entailed"}'}}]},
            )

        client = LLMClient(
            provider="openrouter",
            model="test-model",
            api_key="sk-test",
            cache_dir=tmp_path,
            cache_enabled=False,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        verifier = CitationVerifier(llm_client=client, use_llm_judge=True)
        chunks = [("asyncio runs coroutines on an event loop.", make_meta("a.md", 0), 0.9)]
        ver = verifier.verify("Asyncio executes coroutines via an event loop [1].", chunks)
        assert ver.judge_mode == "llm"
        assert ver.faithfulness_score == 1.0


class TestGeneratorPhase2Integration:
    def test_generator_abstains_before_calling_llm_when_score_low(self, monkeypatch):
        called = []
        monkeypatch.setattr("app.generation.generator.ollama.chat", lambda **kw: called.append(kw))
        gen = Generator(model_name="test-model", abstention_enabled=True, abstention_min_score=0.5)
        chunks = [("weak match", make_meta("a.md", 0), 0.1)]

        result = gen.generate_answer("What is X?", chunks)

        assert result["abstained"] is True
        assert result["final_answer"] == ABSTENTION_RESPONSE
        assert called == []
        assert result["verification"]["judge_mode"] == "gate"

    def test_generator_attaches_verification_metadata(self, monkeypatch):
        monkeypatch.setattr(
            "app.generation.generator.ollama.chat",
            lambda **kw: {"message": {"content": "pathlib handles filesystem paths [1]."}},
        )
        gen = Generator(model_name="test-model")
        chunks = [("pathlib handles filesystem paths cleanly.", make_meta("pathlib.md", 0, file_name="pathlib.md"), 0.9)]

        result = gen.generate_answer("What does pathlib do?", chunks)

        assert result["abstained"] is False
        assert result["verification"]["faithfulness_score"] == 1.0
        assert result["verification"]["citation_precision"] == 1.0
