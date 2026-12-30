"""Core hybrid retrieval pipeline (dense VectorStore + sparse BM25 + fusion + optional reranking).

Experimental Phase 3-5 extensions (query rewriting, expansion, PRF, adaptive routing,
Native BGE-M3, LTR, MMR diversity) are isolated in `experiments/retrieval_pipeline.py`
and only invoked when explicitly enabled via configuration.
"""

from __future__ import annotations

import logging

from app.core.runtime_config import RetrievalConfig
from app.retrieval.fusion import chunk_identity, fuse_query_variants, fuse_results, normalize_scores
from app.retrieval.native_bge import NativeBGEBackend
from app.retrieval.prf import PseudoRelevanceFeedback
from app.retrieval.query_router import QueryDecision, QueryGate
from app.retrieval.reranker import Reranker
from app.retrieval.rewriter import QueryRewriter
from app.vector_store.bm25_store import BM25Store
from app.vector_store.chroma_store import VectorStore
from experiments.retrieval_pipeline import (
    ExperimentalRetrievalPipeline,
    ResolvedRetrievalParams,
    adaptive_weights,
    apply_lexical_overlap_boost,
    apply_query_intent_boost,
    build_component_trace,
    confidence_score,
    content_token_set,
    extract_acronyms,
    has_lexical_signal,
    policy_enabled,
)

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store | None = None,
        reranker: Reranker | None = None,
        rewriter: QueryRewriter | None = None,
        query_gate: QueryGate | None = None,
        native_backend: NativeBGEBackend | None = None,
        native_chunks: list[tuple[str, dict]] | None = None,
        prf: PseudoRelevanceFeedback | None = None,
        ltr_ranker: object | None = None,
    ):
        self.vector_store = vector_store
        self.bm25_store = bm25_store or BM25Store()
        self.rewriter = rewriter or QueryRewriter()
        self.query_gate = query_gate or QueryGate()
        self.last_trace: dict[str, object] = {}
        self.native_backend = native_backend
        self.native_chunks = native_chunks or []
        self.prf = prf or PseudoRelevanceFeedback()
        self.ltr_ranker = ltr_ranker
        self._last_component_trace: list[dict[str, object]] = []
        # Allow the caller (e.g. tuning UI) to supply a preloaded reranker so
        # we don't pay the CrossEncoder load cost on every trial.
        self.reranker = reranker or Reranker()
        self._experimental_pipeline = ExperimentalRetrievalPipeline(self)

    # ------------------------------------------------------------------
    # Core candidate fetching and result finalization
    # ------------------------------------------------------------------

    def _fetch_candidates(
        self,
        query: str,
        *,
        initial_k: int,
        dense_weight: float,
        sparse_weight: float,
    ) -> tuple[list[tuple[str, dict, float]], list[tuple[str, dict, float]]]:
        dense_results: list[tuple[str, dict, float]] = []
        sparse_results: list[tuple[str, dict, float]] = []

        if dense_weight > 0:
            chroma_res = self.vector_store.query(query_text=query, n_results=initial_k)
            if chroma_res and chroma_res.get("documents") and len(chroma_res["documents"]) > 0:
                docs = chroma_res["documents"][0]
                metas = chroma_res["metadatas"][0] if chroma_res.get("metadatas") else [{}] * len(docs)
                dists = chroma_res["distances"][0] if chroma_res.get("distances") else [0.0] * len(docs)
                for content, meta, distance in zip(docs, metas, dists, strict=True):
                    dense_results.append((content, meta, distance))

        if sparse_weight > 0:
            sparse_results = self.bm25_store.query(query_text=query, n_results=initial_k)

        return dense_results, sparse_results

    def _finalize_results(
        self,
        query: str,
        final_results: list[list],
        *,
        params: ResolvedRetrievalParams,
    ) -> list[tuple[str, dict, float]]:
        if params.reranker_on:
            candidate_pool = params.rerank_candidate_pool
            if candidate_pool is None:
                candidate_pool = max(params.rerank_top_n * 2, params.resolved_top_k)
            candidate_count = max(params.resolved_top_k, candidate_pool)
            candidates = [(content, meta, score) for content, meta, score in final_results[:candidate_count]]
            return self.reranker.rerank(
                query,
                candidates,
                top_n=params.resolved_top_k,
                enabled=True,
            )

        return [tuple(result) for result in final_results[: params.resolved_top_k]]

    def _retrieve_core(
        self,
        query: str,
        *,
        params: ResolvedRetrievalParams,
    ) -> list[tuple[str, dict, float]]:
        """Validated production hybrid retrieval path (dense + BM25 + fusion + optional rerank)."""
        initial_k = max(params.resolved_top_k, params.candidate_depth)
        dense_results, sparse_results = self._fetch_candidates(
            query,
            initial_k=initial_k,
            dense_weight=params.dense_weight,
            sparse_weight=params.sparse_weight,
        )
        final_results = fuse_results(
            dense_results,
            sparse_results,
            dense_weight=params.dense_weight,
            sparse_weight=params.sparse_weight,
            strategy=params.fusion_strategy,
            rrf_k=params.rrf_k,
        )
        component_trace = build_component_trace(query, dense_results, sparse_results, final_results)
        self._last_component_trace = component_trace
        self.last_trace = {
            "rewrite_applied": False,
            "expansion_applied": False,
            "query_variant_count": 1,
            "query_variant_labels": ["original"],
            "confidence_score": None,
            "confidence_triggered": False,
            "prf_applied": False,
            "prf_terms": (),
            "prf_feedback_query": None,
            "prf_depth": None,
            "candidate_features": component_trace,
            "ltr_applied": False,
            "ltr_backend": None,
            "diversity_applied": False,
            "lexical_overlap_weight": 0.0,
        }
        return self._finalize_results(query, final_results, params=params)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        chat_history: list[dict[str, str]] | None = None,
        config: RetrievalConfig | None = None,
    ) -> list[tuple[str, dict, float]]:
        params = ResolvedRetrievalParams.resolve(top_k=top_k, config=config)
        if not params.uses_experimental_features():
            return self._retrieve_core(query, params=params)
        return self._experimental_pipeline.run(query, params=params, chat_history=chat_history)

    def format_context(self, retrieved_chunks: list[tuple[str, dict, float]]) -> str:
        context_parts = []
        for i, (content, meta, _) in enumerate(retrieved_chunks, start=1):
            source = meta.get("file_name", "Unknown Source")
            chunk_index = meta.get("chunk_index", "?")
            context_parts.append(f"--- Source [{i}]: {source} (Chunk {chunk_index}) ---\n{content}\n")
        return "\n".join(context_parts)

    # ------------------------------------------------------------------
    # Backward-compatible helper delegations for existing unit tests
    # ------------------------------------------------------------------

    def _normalize_scores(
        self, results: list[tuple[str, dict, float]], invert: bool = False
    ) -> list[tuple[str, dict, float]]:
        return normalize_scores(results, invert=invert)

    def _chunk_identity(self, meta: dict, content: str) -> tuple:
        return chunk_identity(meta, content)

    def _extract_acronyms(self, query: str) -> list[str]:
        return extract_acronyms(query)

    def _has_lexical_signal(self, query: str) -> bool:
        return has_lexical_signal(query)

    @staticmethod
    def _content_token_set(text: str) -> set[str]:
        return content_token_set(text)

    def _apply_lexical_overlap_boost(self, query: str, results: list[list], weight: float) -> None:
        apply_lexical_overlap_boost(query, results, weight)

    def _adaptive_weights(self, query: str, dense_weight: float, sparse_weight: float) -> tuple[float, float]:
        return adaptive_weights(query, dense_weight, sparse_weight)

    def _apply_query_intent_boost(self, query: str, combined_scores: dict[tuple, list]) -> None:
        apply_query_intent_boost(query, combined_scores)

    def _component_trace(
        self,
        query: str,
        dense_results: list[tuple[str, dict, float]],
        sparse_results: list[tuple[str, dict, float]],
        fused_results: list[list],
        native_trace: list[dict[str, object]] | None = None,
    ) -> list[dict[str, object]]:
        return build_component_trace(query, dense_results, sparse_results, fused_results, native_trace=native_trace)

    def _fuse_results(
        self,
        dense_results: list[tuple[str, dict, float]],
        sparse_results: list[tuple[str, dict, float]],
        *,
        dense_weight: float,
        sparse_weight: float,
        strategy: str,
        rrf_k: int,
    ) -> list[list]:
        return fuse_results(
            dense_results,
            sparse_results,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            strategy=strategy,
            rrf_k=rrf_k,
        )

    def _fuse_query_variants(
        self,
        streams: list[tuple[str, list[tuple[str, dict, float]], float]],
        *,
        strategy: str,
        rrf_k: int,
    ) -> list[list]:
        return fuse_query_variants(streams, strategy=strategy, rrf_k=rrf_k)

    def _retrieve_single_query(self, query: str, **kwargs):
        return self._experimental_pipeline.retrieve_single_query(query, **kwargs)

    @staticmethod
    def _confidence_score(
        results: list[list],
        dense_results: list[tuple[str, dict, float]],
        sparse_results: list[tuple[str, dict, float]],
        chunk_identity_fn=chunk_identity,
    ) -> float:
        return confidence_score(results, dense_results, sparse_results, chunk_identity_fn)

    @staticmethod
    def _policy_enabled(enabled: bool, policy: str, decision: QueryDecision, variant: str) -> bool:
        return policy_enabled(enabled, policy, decision, variant)
