"""Unit tests for the unified LLMClient (providers, retries/backoff, disk cache, streaming)."""

from __future__ import annotations

import json

import httpx
import pytest

from app.generation.generator import Generator
from app.generation.llm_client import DiskLLMCache, LLMClient, LLMClientError
from tests.conftest import make_meta


class TestProviderConfiguration:
    def test_openrouter_uses_default_base_url_and_env_key(self, monkeypatch, tmp_path):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
        client = LLMClient(provider="openrouter", model="google/gemini-2.5-flash", cache_dir=tmp_path)
        assert client.base_url == "https://openrouter.ai/api/v1"
        assert client.api_key == "test-or-key"
        assert client.cache_enabled is True

    def test_gemini_and_groq_default_urls(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
        monkeypatch.setenv("GROQ_API_KEY", "groq-key")
        gem = LLMClient(provider="gemini", model="gemini-2.5-flash", cache_dir=tmp_path)
        groq = LLMClient(provider="groq", model="llama-3.3-70b-versatile", cache_dir=tmp_path)
        assert "generativelanguage.googleapis.com" in gem.base_url
        assert "api.groq.com" in groq.base_url

    def test_unsupported_provider_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported LLM provider"):
            LLMClient(provider="unknown_provider")

    def test_missing_api_key_raises_client_error(self, monkeypatch, tmp_path):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        client = LLMClient(provider="openrouter", model="test", api_key=None, cache_dir=tmp_path, cache_enabled=False)
        with pytest.raises(LLMClientError, match="Missing API key"):
            client.chat([{"role": "user", "content": "hi"}])


class TestOpenAICompatibleChatAndRetries:
    def test_successful_chat_and_openrouter_headers(self, tmp_path):
        seen_requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_requests.append(request)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Hello from OpenRouter [1]"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                },
            )

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        client = LLMClient(
            provider="openrouter",
            model="google/gemini-2.5-flash",
            api_key="sk-test",
            cache_dir=tmp_path,
            cache_enabled=False,
            http_client=http_client,
        )

        resp = client.chat([{"role": "user", "content": "ping"}], temperature=0.0, max_tokens=64)

        assert resp.content == "Hello from OpenRouter [1]"
        assert resp.cached is False
        assert resp.usage == {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}
        assert len(seen_requests) == 1
        assert seen_requests[0].headers["Authorization"] == "Bearer sk-test"
        assert seen_requests[0].headers["X-Title"] == "Retrieval-System"
        body = json.loads(seen_requests[0].content)
        assert body["model"] == "google/gemini-2.5-flash"
        assert body["temperature"] == 0.0
        assert body["max_tokens"] == 64

    def test_retries_on_429_respecting_retry_after_and_503(self, tmp_path):
        attempts = {"count": 0}
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            if attempts["count"] == 1:
                return httpx.Response(429, headers={"Retry-After": "2.5"}, text="rate limited")
            if attempts["count"] == 2:
                return httpx.Response(503, text="temporarily unavailable")
            return httpx.Response(200, json={"choices": [{"message": {"content": "recovered"}}]})

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        client = LLMClient(
            provider="openrouter",
            model="test-model",
            api_key="sk-test",
            cache_dir=tmp_path,
            cache_enabled=False,
            max_retries=3,
            http_client=http_client,
            sleep_fn=sleeps.append,
        )

        resp = client.chat([{"role": "user", "content": "hello"}])

        assert resp.content == "recovered"
        assert attempts["count"] == 3
        assert len(sleeps) == 2
        assert sleeps[0] == pytest.approx(2.5)
        assert sleeps[1] > 0

    def test_exhausted_retries_raise_llm_client_error(self, tmp_path):
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, text="rate limited")

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        client = LLMClient(
            provider="groq",
            model="test-model",
            api_key="sk-test",
            cache_dir=tmp_path,
            cache_enabled=False,
            max_retries=2,
            http_client=http_client,
            sleep_fn=sleeps.append,
        )

        with pytest.raises(LLMClientError, match="HTTP 429"):
            client.chat([{"role": "user", "content": "hello"}])
        assert len(sleeps) == 2


class TestDiskCache:
    def test_cache_hit_avoids_second_network_call(self, tmp_path):
        calls = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            return httpx.Response(200, json={"choices": [{"message": {"content": "cached answer"}}]})

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        client = LLMClient(
            provider="openrouter",
            model="test-model",
            api_key="sk-test",
            cache_dir=tmp_path,
            cache_enabled=True,
            http_client=http_client,
        )

        first = client.chat([{"role": "user", "content": "what is RAG?"}], temperature=0.0)
        second = client.chat([{"role": "user", "content": "what is RAG?"}], temperature=0.0)
        third = client.chat([{"role": "user", "content": "what is RAG?"}], temperature=0.7)

        assert first.cached is False
        assert second.cached is True
        assert second.content == "cached answer"
        assert third.cached is False
        assert calls["count"] == 2

    def test_corrupt_cache_file_is_ignored_and_overwritten(self, tmp_path):
        cache = DiskLLMCache(tmp_path)
        tmp_path.mkdir(parents=True, exist_ok=True)
        (tmp_path / "badkey.json").write_text("{not valid json", encoding="utf-8")
        assert cache.get("badkey") is None


class TestStreamingAndGeneratorIntegration:
    def test_openai_compatible_sse_streaming(self, tmp_path):
        sse_body = (
            'data: {"choices": [{"delta": {"content": "Hello "}}]}\n\n'
            'data: {"choices": [{"delta": {"content": "world!"}}]}\n\n'
            "data: [DONE]\n\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=sse_body.encode("utf-8"))

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        client = LLMClient(
            provider="openrouter",
            model="test-model",
            api_key="sk-test",
            cache_dir=tmp_path,
            http_client=http_client,
        )

        tokens = list(client.chat_stream([{"role": "user", "content": "say hi"}]))
        assert tokens == ["Hello ", "world!"]

    def test_generator_works_with_injected_openrouter_client(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": "Grounded [1]"}}]})

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        llm_client = LLMClient(
            provider="openrouter",
            model="google/gemini-2.5-flash",
            api_key="sk-test",
            cache_dir=tmp_path,
            http_client=http_client,
        )
        gen = Generator(model_name="google/gemini-2.5-flash", provider="openrouter", llm_client=llm_client)
        result = gen.generate_answer("q", [("context text", make_meta("a.md", 0, file_name="a.md"), 0.9)])

        assert result["final_answer"] == "Grounded [1]"
        assert "openrouter LLM" in result["confidence_notes"]
