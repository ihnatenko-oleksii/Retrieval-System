"""Model-aware Chroma-compatible embedding functions (Qwen3, EmbeddingGemma 2, E5, generic)."""

from __future__ import annotations

from collections.abc import Sequence

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from app.core.config import DEFAULT_QWEN3_QUERY_INSTRUCTION, settings

DEFAULT_EMBEDDINGGEMMA_QUERY_PREFIX = "task: search result | query: "
DEFAULT_EMBEDDINGGEMMA_DOC_PREFIX = "title: none | text: "


def _is_e5_model(model_name: str | None) -> bool:
    """E5-family models require 'passage: '/'query: ' prefixes."""
    name = (model_name or "").lower()
    return name.startswith("intfloat/multilingual-e5") or name.startswith("intfloat/e5-")


def _is_qwen3_model(model_name: str | None) -> bool:
    name = (model_name or "").lower()
    return name.startswith("qwen/qwen3-embedding")


def _is_embeddinggemma_model(model_name: str | None) -> bool:
    """Detect Google EmbeddingGemma / EmbeddingGemma 2 family models."""
    name = (model_name or "").lower()
    return "embeddinggemma" in name


def _detect_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class PrefixedSentenceTransformerEmbeddingFunction:
    """
    Chroma-compatible embedding function that transparently applies
    model-specific task prompts/prefixes:
    - E5: 'passage: ' for documents, 'query: ' for queries
    - Qwen3-Embedding: query-only 'Instruct: ...\\nQuery: ...'
    - EmbeddingGemma / EmbeddingGemma 2: 'title: none | text: ...' for documents,
      'task: search result | query: ...' for queries (with optional Matryoshka truncation)
    """

    def __init__(
        self,
        model_name: str,
        query_instruction: str | None = None,
        truncate_dim: int | None = None,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.truncate_dim = truncate_dim
        self.device = device or _detect_device()
        try:
            self._inner = SentenceTransformerEmbeddingFunction(model_name=model_name, device=self.device)
        except TypeError:
            self._inner = SentenceTransformerEmbeddingFunction(model_name=model_name)
        self._needs_e5_prefix = _is_e5_model(model_name)
        self._needs_qwen3_instruction = _is_qwen3_model(model_name)
        self._needs_embeddinggemma_prompt = _is_embeddinggemma_model(model_name)
        self.query_instruction = (
            DEFAULT_QWEN3_QUERY_INSTRUCTION if query_instruction is None else query_instruction
        )

    def _maybe_truncate(self, vectors: list[list[float]]) -> list[list[float]]:
        if self.truncate_dim is None:
            return vectors
        dim = int(self.truncate_dim)
        truncated: list[list[float]] = []
        for vec in vectors:
            sliced = [float(x) for x in vec[:dim]]
            norm = sum(x * x for x in sliced) ** 0.5
            if norm > 0:
                sliced = [x / norm for x in sliced]
            truncated.append(sliced)
        return truncated

    def _format_document(self, text: str) -> str:
        if self._needs_e5_prefix:
            return f"passage: {text}"
        if self._needs_embeddinggemma_prompt:
            return f"{DEFAULT_EMBEDDINGGEMMA_DOC_PREFIX}{text}"
        return text

    def _format_query(self, text: str) -> str:
        if self._needs_e5_prefix:
            return f"query: {text}"
        if self._needs_qwen3_instruction and self.query_instruction:
            return f"Instruct: {self.query_instruction}\nQuery: {text}"
        if self._needs_embeddinggemma_prompt:
            return f"{DEFAULT_EMBEDDINGGEMMA_QUERY_PREFIX}{text}"
        return text

    def __call__(self, input: Sequence[str]) -> list[list[float]]:
        prepared = [self._format_document(text) for text in input]
        return self._maybe_truncate(self._inner(prepared))

    def embed_query(self, text: str) -> list[float]:
        """Encode a single query string with the model-specific query prefix."""
        prepared = self._format_query(text)
        vectors = self._maybe_truncate(self._inner([prepared]))
        return [float(x) for x in vectors[0]]

    def embedding_dimension(self) -> int | None:
        """Return the loaded model dimension (respecting Matryoshka truncate_dim when set)."""
        if self.truncate_dim is not None:
            return int(self.truncate_dim)
        model = getattr(self._inner, "_model", None)
        getter = getattr(model, "get_sentence_embedding_dimension", None)
        if not callable(getter):
            return None
        dimension = getter()
        return int(dimension) if dimension is not None else None

    def name(self) -> str:
        suffix = f"::d{self.truncate_dim}" if self.truncate_dim is not None else ""
        return f"prefixed::{self.model_name}{suffix}"


def get_embedding_function(
    model_name: str | None = None,
    query_instruction: str | None = None,
    truncate_dim: int | None = None,
) -> PrefixedSentenceTransformerEmbeddingFunction:
    """Returns the configured embedding function with model-aware prefixing."""
    return PrefixedSentenceTransformerEmbeddingFunction(
        model_name=model_name or settings.embedding_model,
        query_instruction=query_instruction,
        truncate_dim=truncate_dim,
    )
