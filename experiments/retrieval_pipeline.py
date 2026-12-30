"""Isolated Phase 3-5 experimental retrieval pipeline and heuristic helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.core.config import settings
from app.core.runtime_config import RetrievalConfig
from app.retrieval.diversity import mmr_select
from app.retrieval.fusion import chunk_identity, fuse_query_variants, fuse_results, normalize_scores
from app.retrieval.ltr import LTRFeatureExtractor
from app.retrieval.prf import PseudoRelevanceFeedback
from app.retrieval.query_router import QueryDecision

if TYPE_CHECKING:
    from app.retrieval.retriever import Retriever


@dataclass(frozen=True)
class ResolvedRetrievalParams:
    resolved_top_k: int
    dense_weight: float
    sparse_weight: float
    reranker_on: bool
    rerank_top_n: int
    rerank_candidate_pool: int | None
    query_rewriting_on: bool
    query_expansion_on: bool
    fusion_strategy: str
    rewrite_policy: str
    expansion_policy: str
    include_original_query: bool
    multi_query_fusion_strategy: str
    original_query_weight: float
    rewrite_query_weight: float
    expansion_query_weight: float
    confidence_routing: bool
    confidence_threshold: float
    candidate_depth: int
    adaptive_routing: bool
    rrf_k: int
    prf_on: bool
    prf_depth: int
    prf_min_confidence: float
    prf_max_terms: int
    prf_weight: float
    native_bge_on: bool
    native_bge_dense_weight: float
    native_bge_sparse_weight: float
    native_bge_colbert_weight: float
    ltr_on: bool
    ltr_candidate_depth: int
    diversity_on: bool
    diversity_relevance_weight: float
    lexical_overlap_weight: float

    @classmethod
    def resolve(
        cls,
        *,
        top_k: int | None = None,
        config: RetrievalConfig | None = None,
    ) -> ResolvedRetrievalParams:
        if config is None:
            resolved_top_k = top_k if top_k is not None else settings.retrieval_top_k
            candidate_depth = settings.retrieval_candidate_depth
            ltr_on = settings.ltr_on
            ltr_candidate_depth = settings.ltr_candidate_depth
            if ltr_on:
                candidate_depth = max(candidate_depth, ltr_candidate_depth)
            params = cls(
                resolved_top_k=resolved_top_k,
                dense_weight=settings.hybrid_search_weights_dense,
                sparse_weight=settings.hybrid_search_weights_sparse,
                reranker_on=settings.reranker_on,
                rerank_top_n=settings.rerank_top_n,
                rerank_candidate_pool=settings.rerank_candidate_pool,
                query_rewriting_on=settings.query_rewriting_on,
                query_expansion_on=settings.query_expansion_on,
                fusion_strategy=settings.fusion_strategy,
                rewrite_policy=settings.rewrite_policy,
                expansion_policy=settings.expansion_policy,
                include_original_query=settings.include_original_query,
                multi_query_fusion_strategy=settings.multi_query_fusion_strategy,
                original_query_weight=settings.original_query_weight,
                rewrite_query_weight=settings.rewrite_query_weight,
                expansion_query_weight=settings.expansion_query_weight,
                confidence_routing=settings.confidence_routing,
                confidence_threshold=settings.confidence_threshold,
                candidate_depth=candidate_depth,
                adaptive_routing=settings.adaptive_routing,
                rrf_k=60,
                prf_on=settings.prf_on,
                prf_depth=settings.prf_depth,
                prf_min_confidence=settings.prf_min_confidence,
                prf_max_terms=settings.prf_max_terms,
                prf_weight=settings.prf_weight,
                native_bge_on=settings.native_bge_on,
                native_bge_dense_weight=settings.native_bge_dense_weight,
                native_bge_sparse_weight=settings.native_bge_sparse_weight,
                native_bge_colbert_weight=settings.native_bge_colbert_weight,
                ltr_on=ltr_on,
                ltr_candidate_depth=ltr_candidate_depth,
                diversity_on=settings.diversity_on,
                diversity_relevance_weight=settings.diversity_relevance_weight,
                lexical_overlap_weight=settings.lexical_overlap_weight,
            )
        else:
            resolved_top_k = top_k if top_k is not None else config.top_k
            candidate_depth = config.candidate_depth or max(resolved_top_k * 6, 20)
            if config.ltr_on:
                candidate_depth = max(candidate_depth, config.ltr_candidate_depth)
            params = cls(
                resolved_top_k=resolved_top_k,
                dense_weight=config.dense_weight,
                sparse_weight=config.sparse_weight,
                reranker_on=config.reranker_on,
                rerank_top_n=config.rerank_top_n,
                rerank_candidate_pool=config.rerank_candidate_pool,
                query_rewriting_on=config.query_rewriting_on,
                query_expansion_on=config.query_expansion_on,
                fusion_strategy=config.fusion_strategy,
                rewrite_policy=config.rewrite_policy,
                expansion_policy=config.expansion_policy,
                include_original_query=config.include_original_query,
                multi_query_fusion_strategy=config.multi_query_fusion_strategy,
                original_query_weight=config.original_query_weight,
                rewrite_query_weight=config.rewrite_query_weight,
                expansion_query_weight=config.expansion_query_weight,
                confidence_routing=config.confidence_routing,
                confidence_threshold=config.confidence_threshold,
                candidate_depth=candidate_depth,
                adaptive_routing=config.adaptive_routing,
                rrf_k=config.rrf_k,
                prf_on=config.prf_on,
                prf_depth=config.prf_depth,
                prf_min_confidence=config.prf_min_confidence,
                prf_max_terms=config.prf_max_terms,
                prf_weight=config.prf_weight,
                native_bge_on=config.native_bge_on,
                native_bge_dense_weight=config.native_bge_dense_weight,
                native_bge_sparse_weight=config.native_bge_sparse_weight,
                native_bge_colbert_weight=config.native_bge_colbert_weight,
                ltr_on=config.ltr_on,
                ltr_candidate_depth=config.ltr_candidate_depth,
                diversity_on=config.diversity_on,
                diversity_relevance_weight=config.diversity_relevance_weight,
                lexical_overlap_weight=config.lexical_overlap_weight,
            )

        if params.resolved_top_k < 1:
            raise ValueError("top_k must be at least 1")
        return params

    def uses_experimental_features(self) -> bool:
        return any(
            (
                self.query_rewriting_on,
                self.query_expansion_on,
                self.confidence_routing,
                self.adaptive_routing,
                self.prf_on,
                self.native_bge_on,
                self.ltr_on,
                self.diversity_on,
                self.lexical_overlap_weight > 0,
            )
        )


def extract_acronyms(query: str) -> list[str]:
    """Return all-uppercase technical tokens without treating `What` as an acronym."""
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{1,9}\b", query or "")
    return [token for token in tokens if token.isupper()]


def has_lexical_signal(query: str) -> bool:
    query = query or ""
    return bool(
        extract_acronyms(query)
        or re.search(r"[`\"'][^`\"']+[`\"']", query)
        or re.search(r"\b\d{3}\b", query)
        or re.search(r"\b[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)+\b", query)
    )


def content_token_set(text: str) -> set[str]:
    stopwords = {"a", "and", "are", "for", "how", "in", "is", "of", "or", "the", "to", "what", "with"}
    return {
        token.casefold()
        for token in re.findall(r"\b[A-Za-z0-9][A-Za-z0-9_-]*\b", text or "")
        if len(token) > 1 and token.casefold() not in stopwords
    }


def apply_lexical_overlap_boost(query: str, results: list[list], weight: float) -> None:
    if weight <= 0 or not results:
        return
    query_tokens = content_token_set(query)
    if not query_tokens:
        return
    for value in results:
        overlap = len(query_tokens & content_token_set(str(value[0]))) / len(query_tokens)
        value[2] = float(value[2]) + weight * overlap


def adaptive_weights(query: str, dense_weight: float, sparse_weight: float) -> tuple[float, float]:
    """Route only from raw query text; benchmark labels never reach this method."""
    if dense_weight <= 0 or sparse_weight <= 0:
        return dense_weight, sparse_weight
    if has_lexical_signal(query):
        return 0.35, 0.65

    if len((query or "").split()) >= 7:
        return 0.8, 0.2
    return dense_weight, sparse_weight


def apply_query_intent_boost(query: str, combined_scores: dict[tuple, list]) -> None:
    acronyms = extract_acronyms(query)
    if not acronyms:
        return
    is_definition_query = bool(re.search(r"\b(co to jest|what is|definition|definicja)\b", (query or "").lower()))

    for acronym in acronyms:
        pattern = re.compile(rf"\b{re.escape(acronym)}\b", re.IGNORECASE)
        for value in combined_scores.values():
            content, meta, score = value
            file_name = str(meta.get("file_name", "")).lower()
            glossary_hint = ("słownik" in file_name) or ("slownik" in file_name) or ("glossary" in file_name)
            acronym_hit = bool(pattern.search(content or ""))
            if acronym_hit:
                if glossary_hint:
                    value[2] = score + (2.0 if is_definition_query else 1.0)
                else:
                    value[2] = score + 0.15


def build_component_trace(
    query: str,
    dense_results: list[tuple[str, dict, float]],
    sparse_results: list[tuple[str, dict, float]],
    fused_results: list[list],
    native_trace: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    """Expose candidate evidence for diagnostics and learned fusion."""
    dense_normalized = normalize_scores(dense_results, invert=True)
    sparse_normalized = normalize_scores(sparse_results)
    by_key: dict[tuple, dict[str, object]] = {}

    def record(content: str, meta: dict) -> dict[str, object]:
        key = chunk_identity(meta, content)
        if key not in by_key:
            by_key[key] = {"content": content, "metadata": meta, "stream_count": 0}
        return by_key[key]

    for rank, (content, meta, score) in enumerate(dense_normalized, start=1):
        value = record(content, meta)
        value.update({"dense_score": score, "dense_rank": rank})
        value["stream_count"] = int(value["stream_count"]) + 1
    for rank, (content, meta, score) in enumerate(sparse_normalized, start=1):
        value = record(content, meta)
        value.update({"sparse_score": score, "sparse_rank": rank})
        value["stream_count"] = int(value["stream_count"]) + 1

    native_by_key: dict[tuple, dict[str, object]] = {}
    if native_trace:
        for item in native_trace:
            metadata = item.get("metadata")
            content = item.get("content")
            if isinstance(metadata, dict) and isinstance(content, str):
                native_by_key[chunk_identity(metadata, content)] = item

    for rank, (content, meta, score) in enumerate(fused_results, start=1):
        value = record(content, meta)
        value["final_score"] = float(score)
        value["candidate_rank"] = rank
        native = native_by_key.get(chunk_identity(meta, content))
        if native:
            for key in (
                "native_dense_score",
                "native_sparse_score",
                "late_interaction_score",
                "native_dense_rank",
                "native_sparse_rank",
                "late_interaction_rank",
            ):
                if key in native:
                    value[key] = native[key]

    return [
        {**value, "query": query}
        for value in sorted(by_key.values(), key=lambda item: int(item.get("candidate_rank", 10**9)))
    ]


def confidence_score(
    results: list[list],
    dense_results: list[tuple[str, dict, float]],
    sparse_results: list[tuple[str, dict, float]],
    chunk_identity_fn=chunk_identity,
) -> float:
    """Estimate confidence from score separation and backend agreement."""
    if not results:
        return 0.0
    if len(results) == 1:
        separation = 0.25
    else:
        top_score = float(results[0][2])
        second_score = float(results[1][2])
        separation = min(1.0, max(0.0, top_score - second_score) * 5.0)

    if dense_results and sparse_results:
        dense_top = chunk_identity_fn(dense_results[0][1], dense_results[0][0])
        sparse_top = chunk_identity_fn(sparse_results[0][1], sparse_results[0][0])
        agreement = 1.0 if dense_top == sparse_top else 0.0
    else:
        agreement = 0.25
    return round(0.5 * separation + 0.5 * agreement, 4)


def policy_enabled(enabled: bool, policy: str, decision: QueryDecision, variant: str) -> bool:
    if not enabled or policy == "never":
        return False
    if policy == "always":
        return True
    return decision.should_rewrite if variant == "rewrite" else decision.should_expand


class ExperimentalRetrievalPipeline:
    """Runs Phase 3-5 experimental retrieval extensions on top of a core Retriever."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    def retrieve_single_query(
        self,
        query: str,
        *,
        resolved_top_k: int,
        dense_weight: float,
        sparse_weight: float,
        fusion_strategy: str,
        candidate_depth: int,
        adaptive_routing: bool,
        raw_query: str,
        rrf_k: int,
        native_bge_on: bool = False,
        native_bge_dense_weight: float = 0.4,
        native_bge_sparse_weight: float = 0.3,
        native_bge_colbert_weight: float = 0.3,
    ) -> tuple[list[list], list[tuple[str, dict, float]], list[tuple[str, dict, float]]]:
        """Run stage 1 dense/sparse retrieval for one query variant with optional experimental features."""
        initial_k = max(resolved_top_k, candidate_depth)
        effective_dense_weight, effective_sparse_weight = dense_weight, sparse_weight
        if adaptive_routing:
            effective_dense_weight, effective_sparse_weight = adaptive_weights(
                raw_query,
                dense_weight,
                sparse_weight,
            )

        dense_results, sparse_results = self.retriever._fetch_candidates(
            query,
            initial_k=initial_k,
            dense_weight=effective_dense_weight,
            sparse_weight=effective_sparse_weight,
        )

        native_trace: list[dict[str, object]] = []
        if native_bge_on:
            if self.retriever.native_backend is None:
                raise RuntimeError("native BGE-M3 retrieval requested but no backend was configured")
            seen: set[tuple] = set()
            native_candidates: list[tuple[str, dict]] = []
            for content, meta, _ in [*dense_results, *sparse_results]:
                key = chunk_identity(meta, content)
                if key not in seen:
                    seen.add(key)
                    native_candidates.append((content, meta))
            if not native_candidates:
                native_candidates = list(self.retriever.native_chunks)
            native_result = self.retriever.native_backend.search(
                query,
                native_candidates,
                top_n=initial_k,
                dense_weight=native_bge_dense_weight,
                sparse_weight=native_bge_sparse_weight,
                colbert_weight=native_bge_colbert_weight,
            )
            dense_results = [(content, meta, -score) for content, meta, score in native_result.results]
            native_trace = [
                {
                    **trace,
                    "content": candidate.content,
                    "metadata": candidate.metadata,
                    "native_dense_score": candidate.dense_score,
                    "native_sparse_score": candidate.sparse_score,
                    "late_interaction_score": candidate.late_interaction_score,
                    "native_dense_rank": candidate.dense_rank,
                    "native_sparse_rank": candidate.sparse_rank,
                    "late_interaction_rank": candidate.late_interaction_rank,
                }
                for candidate, trace in zip(native_result.candidate_scores, native_result.trace, strict=True)
            ]

        final_results = fuse_results(
            dense_results,
            sparse_results,
            dense_weight=effective_dense_weight,
            sparse_weight=effective_sparse_weight,
            strategy=fusion_strategy,
            rrf_k=rrf_k,
        )
        if adaptive_routing and effective_sparse_weight > 0:
            combined_scores = {
                chunk_identity(meta, content): [content, meta, score] for content, meta, score in final_results
            }
            apply_query_intent_boost(raw_query, combined_scores)
            final_results = sorted(combined_scores.values(), key=lambda value: value[2], reverse=True)

        self.retriever._last_component_trace = build_component_trace(
            query,
            dense_results,
            sparse_results,
            final_results,
            native_trace=native_trace,
        )
        return final_results, dense_results, sparse_results

    def run(
        self,
        query: str,
        *,
        params: ResolvedRetrievalParams,
        chat_history: list[dict[str, str]] | None = None,
    ) -> list[tuple[str, dict, float]]:
        decision = self.retriever.query_gate.decide(query)
        rewrite_requested = policy_enabled(params.query_rewriting_on, params.rewrite_policy, decision, "rewrite")
        expansion_requested = policy_enabled(params.query_expansion_on, params.expansion_policy, decision, "expansion")
        potential_variant = rewrite_requested or expansion_requested
        include_original_effective = params.include_original_query or (expansion_requested and not rewrite_requested)
        need_original = (
            include_original_effective or params.confidence_routing or params.prf_on or not potential_variant
        )

        single_kwargs = dict(
            resolved_top_k=params.resolved_top_k,
            dense_weight=params.dense_weight,
            sparse_weight=params.sparse_weight,
            fusion_strategy=params.fusion_strategy,
            candidate_depth=params.candidate_depth,
            adaptive_routing=params.adaptive_routing,
            raw_query=query,
            rrf_k=params.rrf_k,
            native_bge_on=params.native_bge_on,
            native_bge_dense_weight=params.native_bge_dense_weight,
            native_bge_sparse_weight=params.native_bge_sparse_weight,
            native_bge_colbert_weight=params.native_bge_colbert_weight,
        )

        original_results: list[list] = []
        original_dense: list[tuple[str, dict, float]] = []
        original_sparse: list[tuple[str, dict, float]] = []
        original_component_trace: list[dict[str, object]] = []
        if need_original:
            original_results, original_dense, original_sparse = self.retrieve_single_query(query, **single_kwargs)
            original_component_trace = list(self.retriever._last_component_trace)

        conf_score = None
        confidence_triggered = False
        if (params.confidence_routing or params.prf_on) and need_original:
            conf_score = confidence_score(
                original_results,
                original_dense,
                original_sparse,
                chunk_identity,
            )
            if conf_score < params.confidence_threshold and not decision.protected_signals:
                if params.query_rewriting_on and params.rewrite_policy == "selective":
                    rewrite_requested = True
                    confidence_triggered = True
                if params.query_expansion_on and params.expansion_policy == "selective":
                    expansion_requested = True
                    confidence_triggered = True

        prf_results: list[list] = []
        prf_applied = False
        prf_terms: tuple[str, ...] = ()
        prf_feedback_query: str | None = None
        if params.prf_on and need_original and original_results:
            feedback = PseudoRelevanceFeedback(max_terms=params.prf_max_terms).build_query(
                query,
                [str(result[0]) for result in original_results],
                depth=params.prf_depth,
            )
            should_apply = self.retriever.prf.should_apply(
                query,
                confidence=float(conf_score or 0.0),
                threshold=params.prf_min_confidence,
                has_results=bool(original_results),
                protected_signals=tuple(decision.protected_signals),
            )
            if should_apply and feedback.terms:
                prf_feedback_query = feedback.query
                prf_terms = feedback.terms
                prf_results, _, _ = self.retrieve_single_query(feedback.query, **single_kwargs)
                prf_applied = bool(prf_results)

        streams: list[tuple[str, list[tuple[str, dict, float]], float]] = []
        if prf_results:
            streams.append(("original", original_results, params.original_query_weight))
            streams.append(("prf", prf_results, params.prf_weight))
        elif include_original_effective or not (rewrite_requested or expansion_requested):
            streams.append(("original", original_results, params.original_query_weight))

        rewrite_applied = False
        expansion_applied = False
        if rewrite_requested:
            rewritten_query = self.retriever.rewriter.rewrite_query(
                query,
                chat_history=chat_history,
                enabled=True,
            )
            rewrite_applied = True
            if rewritten_query and rewritten_query != query:
                rewritten_results, _, _ = self.retrieve_single_query(rewritten_query, **single_kwargs)
                streams.append(("rewrite", rewritten_results, params.rewrite_query_weight))

        if expansion_requested:
            expansion_queries = self.retriever.rewriter.expand_query(query, enabled=True)
            expansion_applied = True
            for expansion_query in expansion_queries:
                if not expansion_query or expansion_query == query:
                    continue
                expanded_results, _, _ = self.retrieve_single_query(expansion_query, **single_kwargs)
                streams.append(("expansion", expanded_results, params.expansion_query_weight))

        if not streams:
            if not original_results:
                original_results, _, _ = self.retrieve_single_query(query, **single_kwargs)
            streams.append(("original", original_results, params.original_query_weight))

        final_results = fuse_query_variants(
            streams,
            strategy=params.multi_query_fusion_strategy,
            rrf_k=params.rrf_k,
        )
        apply_lexical_overlap_boost(query, final_results, params.lexical_overlap_weight)
        final_results = sorted(final_results, key=lambda value: value[2], reverse=True)

        ltr_applied = False
        if params.ltr_on:
            if self.retriever.ltr_ranker is None:
                raise RuntimeError("learned ranking requested but no fitted LTR ranker was configured")
            feature_records = [LTRFeatureExtractor.extract(query, record) for record in original_component_trace]
            if feature_records:
                predictions = self.retriever.ltr_ranker.predict(LTRFeatureExtractor.matrix(feature_records))
                predictions_by_key = {
                    chunk_identity(record["metadata"], str(record["content"])): float(prediction)
                    for record, prediction in zip(original_component_trace, predictions, strict=True)
                }
                final_results = sorted(
                    final_results,
                    key=lambda result: predictions_by_key.get(chunk_identity(result[1], result[0]), float("-inf")),
                    reverse=True,
                )
                ltr_applied = True

        diversity_applied = False
        if params.diversity_on:
            final_results = mmr_select(
                final_results,
                top_k=params.resolved_top_k,
                relevance_weight=params.diversity_relevance_weight,
            )
            diversity_applied = True

        self.retriever.last_trace = {
            "rewrite_applied": rewrite_applied,
            "expansion_applied": expansion_applied,
            "query_variant_count": len(streams),
            "query_variant_labels": [label for label, _, _ in streams],
            "gate_should_rewrite": decision.should_rewrite,
            "gate_should_expand": decision.should_expand,
            "gate_protected_signals": decision.protected_signals,
            "gate_reasons": decision.reasons,
            "confidence_score": conf_score,
            "confidence_triggered": confidence_triggered,
            "prf_applied": prf_applied,
            "prf_terms": prf_terms,
            "prf_feedback_query": prf_feedback_query,
            "prf_depth": params.prf_depth if params.prf_on else None,
            "candidate_features": original_component_trace,
            "ltr_applied": ltr_applied,
            "ltr_backend": getattr(self.retriever.ltr_ranker, "backend_name", None) if ltr_applied else None,
            "diversity_applied": diversity_applied,
            "lexical_overlap_weight": params.lexical_overlap_weight,
        }

        return self.retriever._finalize_results(query, final_results, params=params)
