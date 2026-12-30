"""Unified LLM client supporting local Ollama and OpenAI-compatible cloud APIs.

Supported providers:
- `ollama` (local-first default)
- `openrouter` (https://openrouter.ai/api/v1, reads LLM_API_KEY or OPENROUTER_API_KEY)
- `gemini` (https://generativelanguage.googleapis.com/v1beta/openai, reads LLM_API_KEY or GEMINI_API_KEY)
- `groq` (https://api.groq.com/openai/v1, reads LLM_API_KEY or GROQ_API_KEY)
- `openai` / `openai_compatible` (reads LLM_BASE_URL and LLM_API_KEY or OPENAI_API_KEY)

Features:
- Exponential backoff with jitter and Retry-After handling on HTTP 429 / 5xx / transient errors.
- Deterministic atomic JSON on-disk response caching to protect free-tier quotas.
- Synchronous chat completion and streaming iterator interfaces.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import ollama

from app.core.config import settings

logger = logging.getLogger(__name__)

PROVIDER_DEFAULTS: dict[str, tuple[str, str]] = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openai_compatible": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LLMClientError(RuntimeError):
    """Raised when an LLM provider request fails after retries."""


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    provider: str
    cached: bool = False
    usage: dict[str, Any] | None = None
    latency_ms: float = 0.0


class DiskLLMCache:
    """Deterministic atomic JSON response cache keyed by SHA-256 of canonical request payload."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)

    @staticmethod
    def build_key(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._entry_path(key)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("content"), str):
                return data
        except (OSError, json.JSONDecodeError):
            logger.warning("Ignoring corrupt LLM cache entry: %s", path.name)
        return None

    def set(self, key: str, record: dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self._entry_path(key)
        fd, tmp_path = tempfile.mkstemp(dir=self.cache_dir, prefix=f".{key}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, target)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise


class LLMClient:
    """Unified chat client for Ollama and OpenAI-compatible APIs with caching and retry/backoff."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        cache_dir: str | Path | None = None,
        cache_enabled: bool | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        backoff_base_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
        http_client: httpx.Client | None = None,
        ollama_chat_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider = (provider or settings.llm_provider or "ollama").strip().lower()
        self.model = model or settings.llm_model
        self.timeout_seconds = (
            float(timeout_seconds) if timeout_seconds is not None else float(settings.llm_timeout_seconds)
        )
        self.max_retries = int(max_retries) if max_retries is not None else int(settings.llm_max_retries)
        self.backoff_base_seconds = backoff_base_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self._http_client = http_client
        self._ollama_chat_fn = ollama_chat_fn
        self._sleep = sleep_fn

        if self.provider != "ollama" and self.provider not in PROVIDER_DEFAULTS:
            supported = ", ".join(["ollama", *sorted(PROVIDER_DEFAULTS)])
            raise ValueError(f"Unsupported LLM provider '{self.provider}'. Supported: {supported}")

        default_url, default_key_env = PROVIDER_DEFAULTS.get(self.provider, ("", ""))
        resolved_base_url = base_url or settings.llm_base_url or default_url
        self.base_url = resolved_base_url.rstrip("/") if resolved_base_url else ""

        resolved_key = api_key or settings.llm_api_key
        if not resolved_key and default_key_env:
            resolved_key = os.environ.get(default_key_env)
        self.api_key = resolved_key

        # Default disk caching on for remote API providers (preserves free-tier quotas),
        # and off for local Ollama unless explicitly enabled.
        if cache_enabled is None:
            self.cache_enabled = bool(settings.llm_cache_enabled) and self.provider != "ollama"
        else:
            self.cache_enabled = bool(cache_enabled)
        self.cache = DiskLLMCache(cache_dir or settings.llm_cache_dir)

    def _build_cache_key(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        seed: int | None,
        extra_params: dict[str, Any] | None,
    ) -> str:
        payload = {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "extra_params": extra_params or {},
        }
        return self.cache.build_key(payload)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/ihnatenko-oleksii/Retrieval-System"
            headers["X-Title"] = "Retrieval-System"
        return headers

    def _compute_backoff(self, attempt: int, retry_after_header: str | None = None) -> float:
        if retry_after_header:
            try:
                parsed = float(retry_after_header)
                if parsed >= 0:
                    return min(parsed, self.max_backoff_seconds)
            except ValueError:
                pass
        base = min(self.backoff_base_seconds * (2**attempt), self.max_backoff_seconds)
        jitter = random.uniform(0.0, min(0.5, base * 0.25))
        return min(base + jitter, self.max_backoff_seconds)

    @staticmethod
    def _extract_ollama_content(response: Any) -> str:
        if isinstance(response, dict):
            return str(response.get("message", {}).get("content", ""))
        message = getattr(response, "message", None)
        return str(getattr(message, "content", "") or "")

    def _chat_ollama(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        seed: int | None,
        options: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any] | None]:
        merged_options: dict[str, Any] = dict(options or {})
        if temperature is not None and "temperature" not in merged_options:
            merged_options["temperature"] = temperature
        if max_tokens is not None and "num_predict" not in merged_options:
            merged_options["num_predict"] = max_tokens
        if seed is not None and "seed" not in merged_options:
            merged_options["seed"] = seed

        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if merged_options:
            kwargs["options"] = merged_options

        response = self._ollama_chat_fn(**kwargs) if self._ollama_chat_fn is not None else ollama.chat(**kwargs)
        return self._extract_ollama_content(response), None

    def _chat_openai_compatible(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        seed: int | None,
        extra_params: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any] | None]:
        if not self.base_url:
            raise LLMClientError(f"LLM_BASE_URL is required for provider '{self.provider}'.")
        if not self.api_key:
            _, env_hint = PROVIDER_DEFAULTS.get(self.provider, ("", "LLM_API_KEY"))
            raise LLMClientError(
                f"Missing API key for provider '{self.provider}'. Set LLM_API_KEY or {env_hint}."
            )

        body: dict[str, Any] = {"model": model, "messages": messages}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if seed is not None:
            body["seed"] = seed
        if extra_params:
            body.update(extra_params)

        url = f"{self.base_url}/chat/completions"
        headers = self._headers()
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.timeout_seconds)

        try:
            last_error: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.post(url, json=body, headers=headers)
                except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        delay = self._compute_backoff(attempt)
                        logger.warning(
                            "Transient %s error calling %s (attempt %d/%d); retrying in %.2fs",
                            type(exc).__name__,
                            self.provider,
                            attempt + 1,
                            self.max_retries + 1,
                            delay,
                        )
                        self._sleep(delay)
                        continue
                    raise LLMClientError(f"Network error calling {self.provider}: {exc}") from exc

                if response.status_code in RETRYABLE_STATUS_CODES:
                    retry_after = response.headers.get("Retry-After")
                    last_error = LLMClientError(
                        f"HTTP {response.status_code} from {self.provider}: {response.text[:200]}"
                    )
                    if attempt < self.max_retries:
                        delay = self._compute_backoff(attempt, retry_after_header=retry_after)
                        logger.warning(
                            "HTTP %d from %s (attempt %d/%d); retrying in %.2fs",
                            response.status_code,
                            self.provider,
                            attempt + 1,
                            self.max_retries + 1,
                            delay,
                        )
                        self._sleep(delay)
                        continue
                    raise last_error

                if response.status_code >= 400:
                    raise LLMClientError(f"HTTP {response.status_code} from {self.provider}: {response.text[:300]}")

                data = response.json()
                choices = data.get("choices") or []
                if not choices:
                    raise LLMClientError(f"Empty choices returned by {self.provider}")
                message = choices[0].get("message") or {}
                content = str(message.get("content") or "")
                usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
                return content, usage

            raise last_error or LLMClientError(f"Request to {self.provider} failed")
        finally:
            if owns_client:
                client.close()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
        use_cache: bool | None = None,
    ) -> LLMResponse:
        effective_model = model or self.model
        should_cache = self.cache_enabled if use_cache is None else bool(use_cache)
        cache_key = ""
        if should_cache:
            cache_key = self._build_cache_key(
                messages,
                model=effective_model,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                extra_params=extra_params,
            )
            cached = self.cache.get(cache_key)
            if cached is not None:
                return LLMResponse(
                    content=cached["content"],
                    model=str(cached.get("model", effective_model)),
                    provider=str(cached.get("provider", self.provider)),
                    cached=True,
                    usage=cached.get("usage"),
                    latency_ms=0.0,
                )

        start = time.perf_counter()
        if self.provider == "ollama":
            content, usage = self._chat_ollama(
                messages,
                model=effective_model,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                options=options,
            )
        else:
            content, usage = self._chat_openai_compatible(
                messages,
                model=effective_model,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                extra_params=extra_params,
            )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if should_cache and cache_key:
            self.cache.set(
                cache_key,
                {
                    "key": cache_key,
                    "provider": self.provider,
                    "model": effective_model,
                    "content": content,
                    "usage": usage,
                    "cached_at": datetime.now(UTC).isoformat(),
                },
            )

        return LLMResponse(
            content=content,
            model=effective_model,
            provider=self.provider,
            cached=False,
            usage=usage,
            latency_ms=latency_ms,
        )

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Yield incremental text deltas from the configured provider."""
        effective_model = model or self.model
        if self.provider == "ollama":
            kwargs: dict[str, Any] = {"model": effective_model, "messages": messages, "stream": True}
            stream = self._ollama_chat_fn(**kwargs) if self._ollama_chat_fn is not None else ollama.chat(**kwargs)
            for chunk in stream:
                piece = self._extract_ollama_content(chunk)
                if piece:
                    yield piece
            return

        if not self.base_url:
            raise LLMClientError(f"LLM_BASE_URL is required for provider '{self.provider}'.")
        if not self.api_key:
            _, env_hint = PROVIDER_DEFAULTS.get(self.provider, ("", "LLM_API_KEY"))
            raise LLMClientError(
                f"Missing API key for provider '{self.provider}'. Set LLM_API_KEY or {env_hint}."
            )

        body: dict[str, Any] = {"model": effective_model, "messages": messages, "stream": True}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if seed is not None:
            body["seed"] = seed
        if extra_params:
            body.update(extra_params)

        url = f"{self.base_url}/chat/completions"
        headers = self._headers()
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.timeout_seconds)

        try:
            with client.stream("POST", url, json=body, headers=headers) as response:
                if response.status_code >= 400:
                    raise LLMClientError(f"HTTP {response.status_code} from {self.provider}: {response.read()[:300]!r}")
                for line in response.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[len("data:") :].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        yield str(piece)
        finally:
            if owns_client:
                client.close()
