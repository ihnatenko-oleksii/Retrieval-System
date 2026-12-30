"""Bounded Agentic / Corrective RAG (CRAG) orchestrator.

Design goals:
- Keep simple single-hop queries single-shot (zero extra LLM latency).
- Decompose multi-hop queries into 2-3 focused sub-queries and run parallel hybrid retrieval.
- Grade evidence sufficiency (`sufficient`, `ambiguous`, `insufficient`).
- Perform at most 1-2 bounded corrective re-retrievals, or signal clean abstention.
- Emit structured per-stage trace & latency telemetry for observability and benchmarking.
"""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from app.core.runtime_config import RetrievalConfig
from app.generation.llm_client import LLMClient
from app.generation.verifier import content_tokens
from app.retrieval.fusion import fuse_query_variants

logger = logging.getLogger(__name__)

_MULTI_HOP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("comparison", re.compile(r"\b(compare|comparison|difference\s+between|contrast|versus|vs\.?)\b", re.IGNORECASE)),
    ("multi_clause", re.compile(r"\b(and\s+how|and\s+what|as\s+well\s+as|together\s+with|combine\s+\w+\s+with)\b", re.IGNORECASE)),
    ("both_and", re.compile(r"\bboth\b.+\band\b", re.IGNORECASE)),
    ("interaction", re.compile(r"\b(interact\s+with|relationship\s+between|how\s+do\s+.+\s+and\s+.+\s+work)\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class QueryClassification:
    complexity: str  # "simple" | "multi_hop"
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceGrade:
    label: str  # "sufficient" | "ambiguous" | "insufficient"
    top_score: float
    query_coverage: float
    reason: str
    missing_info: str | None = None


@dataclass(frozen=True)
class StageTelemetry:
    stage: str
    latency_ms: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgenticResult:
    query: str
    complexity: str
    results: list[tuple[str, dict, float]]
    abstain: bool
    abstention_reason: str | None
    sub_queries: list[str]
    refinements_used: int
    final_grade: EvidenceGrade
    total_latency_ms: float
    stages: list[StageTelemetry] = field(default_factory=list)

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "complexity": self.complexity,
            "abstain": self.abstain,
            "abstention_reason": self.abstention_reason,
            "sub_queries": self.sub_queries,
            "refinements_used": self.refinements_used,
            "final_grade": asdict(self.final_grade),
            "total_latency_ms": round(self.total_latency_ms, 2),
            "stages": [asdict(s) for s in self.stages],
        }


def classify_query(query: str) -> QueryClassification:
    """Fast deterministic classifier distinguishing simple vs. multi-hop queries."""
    cleaned = (query or "").strip()
    reasons: list[str] = []
    if cleaned.count("?") >= 2:
        reasons.append("multiple_questions")
    for label, pattern in _MULTI_HOP_PATTERNS:
        if pattern.search(cleaned):
            reasons.append(label)
    complexity = "multi_hop" if reasons else "simple"
    return QueryClassification(complexity=complexity, reasons=reasons)


def heuristic_decompose(query: str, max_sub_queries: int = 3) -> list[str]:
    """Deterministic fallback decomposition for multi-hop queries without an LLM."""
    cleaned = (query or "").strip()
    if not cleaned:
        return []

    # 1. Explicit multiple questions separated by '?'
    if cleaned.count("?") >= 2:
        parts = [p.strip() + "?" for p in cleaned.split("?") if p.strip()]
        if len(parts) >= 2:
            return parts[:max_sub_queries]

    # 2. "Compare X and Y" / "Difference between X and Y" / "X vs Y"
    comp_match = re.search(
        r"(?:compare|difference\s+between|contrast)\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)(?:\?|$)",
        cleaned,
        re.IGNORECASE,
    )
    if comp_match:
        left, right = comp_match.group(1).strip(), comp_match.group(2).strip()
        return [left, right][:max_sub_queries]

    vs_match = re.split(r"\s+(?:vs\.?|versus)\s+", cleaned, flags=re.IGNORECASE)
    if len(vs_match) >= 2:
        return [p.strip(" ?") for p in vs_match if p.strip(" ?")][:max_sub_queries]

    # 3. Conjunction split ("and how", "and what", "as well as", ";")
    conj_parts = re.split(r"\s+(?:and\s+(?=how|what|why|when)|as\s+well\s+as)\s+|;\s*", cleaned, flags=re.IGNORECASE)
    conj_parts = [p.strip(" ?") for p in conj_parts if len(p.strip(" ?")) >= 4]
    if len(conj_parts) >= 2:
        return conj_parts[:max_sub_queries]

    return [cleaned]


class AgenticCRAGRetriever:
    """Bounded Agentic / Corrective RAG orchestrator wrapping a core Retriever."""

    def __init__(
        self,
        retriever: Any,
        *,
        llm_client: LLMClient | None = None,
        use_llm_decomposition: bool = False,
        use_llm_grader: bool = False,
        max_sub_queries: int = 3,
        max_refinements: int = 2,
        min_sufficient_score: float = 0.35,
        min_ambiguous_score: float = 0.15,
        min_sufficient_coverage: float = 0.30,
        min_ambiguous_coverage: float = 0.15,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.use_llm_decomposition = bool(use_llm_decomposition and llm_client is not None)
        self.use_llm_grader = bool(use_llm_grader and llm_client is not None)
        self.max_sub_queries = max(1, min(int(max_sub_queries), 4))
        # Hard-bound refinements to [0, 2] to guarantee bounded latency & cost.
        self.max_refinements = max(0, min(int(max_refinements), 2))
        self.min_sufficient_score = float(min_sufficient_score)
        self.min_ambiguous_score = float(min_ambiguous_score)
        self.min_sufficient_coverage = float(min_sufficient_coverage)
        self.min_ambiguous_coverage = float(min_ambiguous_coverage)

    def _decompose_query(self, query: str) -> list[str]:
        if self.use_llm_decomposition and self.llm_client is not None:
            prompt = (
                "Decompose this multi-hop technical question into 2 to 3 concise, independent search sub-queries. "
                'Return ONLY a JSON array of strings, e.g. ["sub-query 1", "sub-query 2"].\n\n'
                f"Question: {query}"
            )
            try:
                resp = self.llm_client.chat(
                    [{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=160,
                    seed=1729,
                    use_cache=True,
                )
                match = re.search(r"\[.*\]", resp.content.strip(), re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    if isinstance(parsed, list):
                        clean = [str(item).strip() for item in parsed if str(item).strip()]
                        if clean:
                            return clean[: self.max_sub_queries]
            except Exception as exc:
                logger.warning("LLM query decomposition failed; using heuristic fallback: %s", exc)
        return heuristic_decompose(query, max_sub_queries=self.max_sub_queries)

    @staticmethod
    def _fuse_preserving_score_scale(
        streams: list[tuple[str, list[tuple[str, dict, float]], float]],
        *,
        strategy: str,
        top_k: int,
    ) -> list[tuple[str, dict, float]]:
        fused = fuse_query_variants(streams, strategy=strategy, rrf_k=60)
        if not fused:
            return []
        max_raw = max((float(s) for _, res, _ in streams for _, _, s in res), default=0.0)
        max_fused = max((float(item[2]) for item in fused), default=0.0)
        scale = (max_raw / max_fused) if (max_raw > 0 and max_fused > 0) else 1.0
        return [(content, meta, round(float(score) * scale, 4)) for content, meta, score in fused[:top_k]]

    def _retrieve_parallel(
        self,
        queries: list[str],
        *,
        top_k: int,
        config: RetrievalConfig | None = None,
    ) -> list[tuple[str, dict, float]]:
        if len(queries) == 1:
            return self.retriever.retrieve(queries[0], top_k=top_k, config=config)

        streams: list[tuple[str, list[tuple[str, dict, float]], float]] = []
        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as executor:
            futures = [executor.submit(self.retriever.retrieve, sub_q, top_k=top_k, config=config) for sub_q in queries]
            for idx, future in enumerate(futures):
                sub_results = future.result()
                if sub_results:
                    streams.append((f"sub_{idx}", sub_results, 1.0))

        if not streams:
            return []
        return self._fuse_preserving_score_scale(streams, strategy="rrf", top_k=top_k)

    def _grade_evidence(
        self,
        query: str,
        chunks: list[tuple[str, dict, float]],
    ) -> EvidenceGrade:
        if not chunks:
            return EvidenceGrade(
                label="insufficient",
                top_score=0.0,
                query_coverage=0.0,
                reason="no_chunks_retrieved",
                missing_info=query,
            )

        top_score = max(float(score) for _, _, score in chunks)
        q_tokens = content_tokens(query)
        evidence_tokens: set[str] = set()
        for content, _, _ in chunks:
            evidence_tokens.update(content_tokens(content))
        missing_tokens = sorted(q_tokens - evidence_tokens)
        coverage = (len(q_tokens & evidence_tokens) / len(q_tokens)) if q_tokens else 1.0

        if self.use_llm_grader and self.llm_client is not None:
            snippets = "\n\n".join(f"[{i}] {content[:500]}" for i, (content, _, _) in enumerate(chunks[:4], start=1))
            prompt = (
                "Grade whether the retrieved passages contain enough information to answer the question. "
                'Return ONLY valid JSON: {"grade": "sufficient"|"ambiguous"|"insufficient", "missing_info": "..."}.\n\n'
                f"Question: {query}\n\nPassages:\n{snippets}"
            )
            try:
                resp = self.llm_client.chat(
                    [{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=128,
                    seed=1729,
                    use_cache=True,
                )
                match = re.search(r"\{.*\}", resp.content.strip(), re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    label = str(parsed.get("grade", "")).strip().lower()
                    if label in {"sufficient", "ambiguous", "insufficient"}:
                        return EvidenceGrade(
                            label=label,
                            top_score=round(top_score, 4),
                            query_coverage=round(coverage, 4),
                            reason="llm_crag_grader",
                            missing_info=parsed.get("missing_info") or (" ".join(missing_tokens[:6]) or None),
                        )
            except Exception as exc:
                logger.warning("LLM CRAG grading failed; falling back to heuristic: %s", exc)

        if top_score >= self.min_sufficient_score and coverage >= self.min_sufficient_coverage:
            return EvidenceGrade(
                label="sufficient",
                top_score=round(top_score, 4),
                query_coverage=round(coverage, 4),
                reason="score_and_coverage_sufficient",
                missing_info=None,
            )
        if top_score >= self.min_ambiguous_score and coverage >= self.min_ambiguous_coverage:
            return EvidenceGrade(
                label="ambiguous",
                top_score=round(top_score, 4),
                query_coverage=round(coverage, 4),
                reason="partial_evidence_coverage",
                missing_info=" ".join(missing_tokens[:6]) or query,
            )
        return EvidenceGrade(
            label="insufficient",
            top_score=round(top_score, 4),
            query_coverage=round(coverage, 4),
            reason="low_score_or_coverage",
            missing_info=" ".join(missing_tokens[:6]) or query,
        )

    def _build_refinement_query(self, original_query: str, grade: EvidenceGrade, attempt: int) -> str:
        if self.use_llm_decomposition and self.llm_client is not None:
            prompt = (
                "The previous retrieval was insufficient. Rewrite a focused search query to find the missing details. "
                "Return ONLY the search query text.\n\n"
                f"Original question: {original_query}\n"
                f"Missing information: {grade.missing_info or 'key technical details'}\n"
                f"Attempt: {attempt}"
            )
            try:
                resp = self.llm_client.chat(
                    [{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=80,
                    seed=1729 + attempt,
                    use_cache=True,
                )
                refined = resp.content.strip().strip("\"'")
                if refined:
                    return refined
            except Exception as exc:
                logger.warning("LLM refinement query failed; using heuristic: %s", exc)

        missing = (grade.missing_info or "").strip()
        if missing and missing.casefold() != original_query.casefold():
            return f"{missing} {original_query}" if attempt == 1 else missing
        return original_query

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        config: RetrievalConfig | None = None,
    ) -> AgenticResult:
        """Execute bounded Agentic / Corrective RAG retrieval with full stage telemetry."""
        total_start = time.perf_counter()
        stages: list[StageTelemetry] = []

        # Stage 1: Classify query complexity
        t0 = time.perf_counter()
        classification = classify_query(query)
        stages.append(
            StageTelemetry(
                stage="classify",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                details={"complexity": classification.complexity, "reasons": classification.reasons},
            )
        )

        # Stage 2: Decompose only for multi-hop queries; keep simple queries single-shot
        if classification.complexity == "multi_hop":
            t0 = time.perf_counter()
            sub_queries = self._decompose_query(query)
            stages.append(
                StageTelemetry(
                    stage="decompose",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    details={"sub_queries": sub_queries},
                )
            )
        else:
            sub_queries = [query]

        # Stage 3: Initial (or parallel multi-hop) hybrid retrieval
        t0 = time.perf_counter()
        current_results = self._retrieve_parallel(sub_queries, top_k=top_k, config=config)
        stages.append(
            StageTelemetry(
                stage="initial_retrieve",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                details={"sub_query_count": len(sub_queries), "retrieved_count": len(current_results)},
            )
        )

        # Stage 4: Grade evidence sufficiency
        t0 = time.perf_counter()
        grade = self._grade_evidence(query, current_results)
        stages.append(
            StageTelemetry(
                stage="grade_initial",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                details=asdict(grade),
            )
        )

        # Stage 5: Bounded corrective re-retrieval (at most max_refinements <= 2)
        refinements_used = 0
        seen_queries = {q.casefold() for q in sub_queries}
        while grade.label != "sufficient" and refinements_used < self.max_refinements:
            refinements_used += 1
            t0 = time.perf_counter()
            refined_q = self._build_refinement_query(query, grade, refinements_used)
            if refined_q.casefold() in seen_queries:
                stages.append(
                    StageTelemetry(
                        stage=f"refine_{refinements_used}_skipped_duplicate",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        details={"refined_query": refined_q},
                    )
                )
                break
            seen_queries.add(refined_q.casefold())

            extra_results = self.retriever.retrieve(refined_q, top_k=top_k, config=config)
            merged_streams = []
            if current_results:
                merged_streams.append(("prior", current_results, 1.0))
            if extra_results:
                merged_streams.append((f"refine_{refinements_used}", extra_results, 0.85))
            if merged_streams:
                current_results = self._fuse_preserving_score_scale(
                    merged_streams, strategy="weighted_rrf", top_k=top_k
                )

            grade = self._grade_evidence(query, current_results)
            stages.append(
                StageTelemetry(
                    stage=f"refine_{refinements_used}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    details={
                        "refined_query": refined_q,
                        "extra_count": len(extra_results),
                        "new_grade": grade.label,
                        "new_coverage": grade.query_coverage,
                    },
                )
            )

        abstain = grade.label == "insufficient"
        abstention_reason = grade.reason if abstain else None
        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        return AgenticResult(
            query=query,
            complexity=classification.complexity,
            results=current_results,
            abstain=abstain,
            abstention_reason=abstention_reason,
            sub_queries=sub_queries,
            refinements_used=refinements_used,
            final_grade=grade,
            total_latency_ms=total_ms,
            stages=stages,
        )
