"""Unit tests for Phase 5 FastAPI /retrieve, /ask/stream (SSE), and latency/trace responses."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.api import endpoints
from tests.conftest import make_meta


@pytest.fixture
def client():
    endpoints.app.dependency_overrides[endpoints.get_vector_store] = lambda: MagicMock()
    endpoints.app.dependency_overrides[endpoints.get_bm25_store] = lambda: MagicMock()
    endpoints.app.dependency_overrides[endpoints.get_retriever] = lambda: MagicMock()
    with TestClient(endpoints.app) as c:
        yield c
    endpoints.app.dependency_overrides.clear()


def test_retrieve_endpoint_returns_passages_latency_and_trace(client):
    meta = make_meta("docs/pathlib.md", 1, file_name="pathlib.md")
    fake_retriever = MagicMock()
    fake_retriever.retrieve.return_value = [("Path.glob matches patterns.", meta, 0.88)]
    fake_retriever.last_trace = {"query_variant_count": 1}
    endpoints.app.dependency_overrides[endpoints.get_retriever] = lambda: fake_retriever

    resp = client.post("/retrieve", json={"query": "How does Path.glob work?", "top_k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["passages"][0]["file_name"] == "pathlib.md"
    assert body["passages"][0]["source_id"] == 1
    assert body["latency_ms"] >= 0.0
    assert body["trace"]["query_variant_count"] == 1


def test_ask_stream_emits_sources_tokens_and_done_verification(client, monkeypatch):
    meta = make_meta("docs/json.md", 0, file_name="json.md")
    fake_retriever = MagicMock()
    fake_retriever.retrieve.return_value = [("json.dumps serializes Python objects to JSON.", meta, 0.92)]
    fake_retriever.last_trace = {}
    endpoints.app.dependency_overrides[endpoints.get_retriever] = lambda: fake_retriever

    def fake_stream_chat(**kw):
        assert kw.get("stream") is True
        yield {"message": {"content": "json.dumps serializes "}}
        yield {"message": {"content": "Python objects to JSON [1]."}}

    monkeypatch.setattr("app.generation.generator.ollama.chat", fake_stream_chat)

    resp = client.post("/ask/stream", json={"query": "What does json.dumps do?", "top_k": 1})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events: list[tuple[str, dict]] = []
    current_event = None
    for line in resp.text.splitlines():
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and current_event:
            events.append((current_event, json.loads(line.split(":", 1)[1].strip())))
            current_event = None

    event_names = [name for name, _ in events]
    assert event_names[0] == "sources"
    assert "token" in event_names
    assert event_names[-1] == "done"
    done_data = events[-1][1]
    assert done_data["abstained"] is False
    assert done_data["verification"]["faithfulness_score"] == 1.0
    assert done_data["latency_ms"]["total"] >= 0.0
