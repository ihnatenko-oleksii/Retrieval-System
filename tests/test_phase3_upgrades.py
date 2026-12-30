"""Unit tests for Phase 3: Contextual Retrieval, EmbeddingGemma 2, and ColBERT/FlashRank rerankers."""

from __future__ import annotations

import httpx
import numpy as np
import pytest

import app.embeddings.embedder as embedder_module
from app.chunking.contextual import ContextualEnricher, build_structural_prefix, extract_document_title
from app.chunking.splitter import RecursiveCharacterTextSplitter
from app.core.models import Document, DocumentMetadata
from app.embeddings.embedder import (
    DEFAULT_EMBEDDINGGEMMA_DOC_PREFIX,
    DEFAULT_EMBEDDINGGEMMA_QUERY_PREFIX,
    PrefixedSentenceTransformerEmbeddingFunction,
    _is_embeddinggemma_model,
)
from app.generation.llm_client import LLMClient
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.reranker import ColBERTMaxSimRerankerModel, Reranker, RerankerUnavailable
from tests.conftest import make_meta


class FakeInnerEmbeddingFunction:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [[1.0, 2.0, 3.0, 4.0] for _ in texts]


class TestContextualRetrieval:
    def _doc(self) -> Document:
        content = "# Python Asyncio Guide\n\n## Task Cancellation\nCalling task.cancel() schedules CancelledError."
        return Document(
            content=content,
            metadata=DocumentMetadata(
                file_path="docs/asyncio.md",
                file_name="asyncio.md",
                extension=".md",
                loader_type="TextLoader",
            ),
        )

    def test_structural_mode_injects_document_and_heading_breadcrumb(self):
        doc = self._doc()
        chunks = RecursiveCharacterTextSplitter(chunk_size=60, chunk_overlap=0).split_document(doc)
        enriched = ContextualEnricher(mode="structural").enrich_chunks(doc, chunks)

        assert extract_document_title(doc) == "Python Asyncio Guide"
        assert build_structural_prefix("Python Asyncio Guide", "Python Asyncio Guide > Task Cancellation").startswith(
            "[Document: Python Asyncio Guide | Section:"
        )
        assert any("[Document: Python Asyncio Guide | Section: Python Asyncio Guide > Task Cancellation]" in c.content for c in enriched)
        assert all(c.metadata.raw_content is not None for c in enriched)
        assert all(c.metadata.contextual_mode == "structural" for c in enriched)

    def test_llm_mode_caches_situational_context_per_chunk(self, tmp_path):
        calls = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "This chunk explains cancelling asyncio tasks."}}]},
            )

        client = LLMClient(
            provider="openrouter",
            model="test-model",
            api_key="sk-test",
            cache_dir=tmp_path,
            cache_enabled=True,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        doc = self._doc()
        chunks = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0).split_document(doc)

        enricher = ContextualEnricher(mode="llm", llm_client=client)
        first = enricher.enrich_chunks(doc, chunks)
        second = enricher.enrich_chunks(doc, chunks)

        assert "Context: This chunk explains cancelling asyncio tasks." in first[0].content
        assert first[0].content == second[0].content
        assert calls["count"] == len(chunks)

    def test_pipeline_with_structural_mode_enriches_directory_chunks(self, tmp_path):
        (tmp_path / "guide.md").write_text("# Storage\n## WAL\nWrite-ahead logging ensures durability.", encoding="utf-8")
        pipeline = IngestionPipeline(chunk_size=50, chunk_overlap=0, contextual_mode="structural")
        chunks = pipeline.process_directory(str(tmp_path))
        assert chunks
        assert any("[Document: Storage" in c.content for c in chunks)


class TestEmbeddingGemma2:
    def test_embeddinggemma_detection_and_prompts(self, monkeypatch):
        assert _is_embeddinggemma_model("google/embeddinggemma-300m") is True
        assert _is_embeddinggemma_model("google/embeddinggemma-2") is True
        assert _is_embeddinggemma_model("Qwen/Qwen3-Embedding-0.6B") is False

        monkeypatch.setattr(embedder_module, "SentenceTransformerEmbeddingFunction", FakeInnerEmbeddingFunction)
        ef = PrefixedSentenceTransformerEmbeddingFunction("google/embeddinggemma-300m", truncate_dim=2)

        doc_vecs = ef(["hello passage"])
        q_vec = ef.embed_query("search query")

        assert ef._inner.calls[0] == [f"{DEFAULT_EMBEDDINGGEMMA_DOC_PREFIX}hello passage"]
        assert ef._inner.calls[1] == [f"{DEFAULT_EMBEDDINGGEMMA_QUERY_PREFIX}search query"]
        assert len(doc_vecs[0]) == 2
        assert len(q_vec) == 2
        assert ef.embedding_dimension() == 2
        assert ef.name() == "prefixed::google/embeddinggemma-300m::d2"


class TestPhase3RerankerBackends:
    def test_colbert_maxsim_math_prefers_exact_token_alignment(self):
        q = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        d_good = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        d_bad = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        mask = np.asarray([1, 1], dtype=np.int32)

        s_good = ColBERTMaxSimRerankerModel.maxsim_score(q, d_good, mask, mask)
        s_bad = ColBERTMaxSimRerankerModel.maxsim_score(q, d_bad, mask, mask)
        assert s_good == pytest.approx(2.0)
        assert s_bad == pytest.approx(1.0)
        assert s_good > s_bad

    def test_auto_backend_detection(self):
        assert Reranker(model_name="answerdotai/answerai-colbert-small-v1")._resolved_backend() == "colbert"
        assert Reranker(model_name="flashrank:ms-marco-MiniLM-L-12-v2")._resolved_backend() == "flashrank"
        assert Reranker(model_name="Qwen/Qwen3-Reranker-0.6B")._resolved_backend() == "qwen3"
        assert Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")._resolved_backend() == "cross_encoder"

    def test_colbert_backend_raises_when_unavailable_on_inference_error(self):
        reranker = Reranker(model_name="answerdotai/answerai-colbert-small-v1", force_load=False)

        class BrokenColBERT:
            def predict(self, pairs):
                raise RuntimeError("boom")

        reranker.model = BrokenColBERT()
        with pytest.raises(RerankerUnavailable, match="inference failed"):
            reranker.rerank("query", [("doc", make_meta("a.md", 0), 0.5)], top_n=1, enabled=True)
