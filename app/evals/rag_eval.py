"""End-to-end RAG generation evaluation metrics cleanly separated from retrieval metrics.

Computes:
- Faithfulness (claim-to-evidence grounding ratio)
- Citation Precision, Citation Recall, and Citation F1
- Abstention Accuracy, Precision, Recall, and F1 (answerable vs. unanswerable queries)
- Paired and single-system bootstrap 95% confidence intervals
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any

from app.generation.verifier import CitationVerifier, VerificationResult


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    ci_low: float
    ci_high: float
    n: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "mean": round(self.mean, 4),
            "ci_low": round(self.ci_low, 4),
            "ci_high": round(self.ci_high, 4),
            "n": self.n,
        }


def bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute a nonparametric percentile bootstrap CI for a single list of per-query scores."""
    if not values:
        return BootstrapCI(mean=0.0, ci_low=0.0, ci_high=0.0, n=0)
    n = len(values)
    point = sum(values) / n
    if n == 1:
        return BootstrapCI(mean=point, ci_low=point, ci_high=point, n=1)

    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    alpha = (1.0 - confidence) / 2.0
    low_idx = max(0, int(alpha * n_resamples))
    high_idx = min(n_resamples - 1, int((1.0 - alpha) * n_resamples))
    return BootstrapCI(mean=point, ci_low=means[low_idx], ci_high=means[high_idx], n=n)


def paired_bootstrap_ci(
    baseline_scores: list[float],
    candidate_scores: list[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute a paired bootstrap 95% CI for `candidate - baseline` per-query deltas."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline_scores and candidate_scores must have equal length")
    deltas = [c - b for b, c in zip(baseline_scores, candidate_scores, strict=True)]
    return bootstrap_ci(deltas, n_resamples=n_resamples, confidence=confidence, seed=seed)


@dataclass(frozen=True)
class RAGEvalCase:
    query: str
    answerable: bool = True
    case_id: str | None = None
    query_type: str = "single_hop"
    reference_answer: str | None = None


@dataclass(frozen=True)
class RAGEvalCaseResult:
    case_id: str
    query: str
    answerable: bool
    query_type: str
    abstained: bool
    abstention_correct: bool
    faithfulness: float
    citation_precision: float
    citation_recall: float
    invalid_citation_count: int
    unsupported_claim_count: int
    final_answer: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RAGEvalSummary:
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    faithfulness: BootstrapCI
    citation_precision: BootstrapCI
    citation_recall: BootstrapCI
    citation_f1: float
    abstention_accuracy: BootstrapCI
    abstention_precision: float
    abstention_recall: float
    abstention_f1: float
    answerable_coverage: float
    invalid_citation_rate: float
    case_results: list[RAGEvalCaseResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "answerable_cases": self.answerable_cases,
            "unanswerable_cases": self.unanswerable_cases,
            "faithfulness": self.faithfulness.to_dict(),
            "citation_precision": self.citation_precision.to_dict(),
            "citation_recall": self.citation_recall.to_dict(),
            "citation_f1": round(self.citation_f1, 4),
            "abstention_accuracy": self.abstention_accuracy.to_dict(),
            "abstention_precision": round(self.abstention_precision, 4),
            "abstention_recall": round(self.abstention_recall, 4),
            "abstention_f1": round(self.abstention_f1, 4),
            "answerable_coverage": round(self.answerable_coverage, 4),
            "invalid_citation_rate": round(self.invalid_citation_rate, 4),
        }


class RAGEvaluator:
    """Evaluates end-to-end RAG answers for faithfulness, citations, and abstention."""

    def __init__(self, verifier: CitationVerifier | None = None) -> None:
        self.verifier = verifier or CitationVerifier()

    def evaluate_case(
        self,
        case: RAGEvalCase,
        generation_output: dict[str, Any],
        retrieved_chunks: list[tuple[str, dict, float]],
    ) -> RAGEvalCaseResult:
        answer = str(generation_output.get("final_answer", ""))
        existing_ver = generation_output.get("verification")

        if isinstance(existing_ver, dict) and "faithfulness_score" in existing_ver:
            abstained = bool(existing_ver.get("abstained", generation_output.get("abstained", False)))
            faithfulness = float(existing_ver["faithfulness_score"])
            cit_prec = float(existing_ver["citation_precision"])
            cit_rec = float(existing_ver["citation_recall"])
            invalid_count = len(existing_ver.get("invalid_citations") or [])
            unsupported_count = len(existing_ver.get("unsupported_claims") or [])
        else:
            ver: VerificationResult = self.verifier.verify(answer, retrieved_chunks)
            abstained = ver.abstained
            faithfulness = ver.faithfulness_score
            cit_prec = ver.citation_precision
            cit_rec = ver.citation_recall
            invalid_count = len(ver.invalid_citations)
            unsupported_count = len(ver.unsupported_claims)

        expected_abstain = not case.answerable
        abstention_correct = abstained == expected_abstain

        return RAGEvalCaseResult(
            case_id=case.case_id or case.query[:32],
            query=case.query,
            answerable=case.answerable,
            query_type=case.query_type,
            abstained=abstained,
            abstention_correct=abstention_correct,
            faithfulness=faithfulness,
            citation_precision=cit_prec,
            citation_recall=cit_rec,
            invalid_citation_count=invalid_count,
            unsupported_claim_count=unsupported_count,
            final_answer=answer,
        )

    def summarize(self, results: list[RAGEvalCaseResult]) -> RAGEvalSummary:
        total = len(results)
        answerable = [r for r in results if r.answerable]
        unanswerable = [r for r in results if not r.answerable]
        answered_answerable = [r for r in answerable if not r.abstained]

        faith_scores = [r.faithfulness for r in answered_answerable]
        cit_prec_scores = [r.citation_precision for r in answered_answerable]
        cit_rec_scores = [r.citation_recall for r in answered_answerable]

        faith_ci = bootstrap_ci(faith_scores)
        cit_prec_ci = bootstrap_ci(cit_prec_scores)
        cit_rec_ci = bootstrap_ci(cit_rec_scores)
        cit_f1 = (
            (2 * cit_prec_ci.mean * cit_rec_ci.mean / (cit_prec_ci.mean + cit_rec_ci.mean))
            if (cit_prec_ci.mean + cit_rec_ci.mean) > 0
            else 0.0
        )

        abstention_flags = [1.0 if r.abstention_correct else 0.0 for r in results]
        abstention_acc_ci = bootstrap_ci(abstention_flags)

        # Positive class for abstention P/R/F1 = "should abstain" (unanswerable)
        tp = sum(1 for r in unanswerable if r.abstained)
        fp = sum(1 for r in answerable if r.abstained)
        fn = sum(1 for r in unanswerable if not r.abstained)
        abs_prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not unanswerable else 0.0)
        abs_rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        abs_f1 = (2 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) > 0 else 0.0

        coverage = len(answered_answerable) / len(answerable) if answerable else 1.0
        invalid_rate = (
            sum(1 for r in answered_answerable if r.invalid_citation_count > 0) / len(answered_answerable)
            if answered_answerable
            else 0.0
        )

        return RAGEvalSummary(
            total_cases=total,
            answerable_cases=len(answerable),
            unanswerable_cases=len(unanswerable),
            faithfulness=faith_ci,
            citation_precision=cit_prec_ci,
            citation_recall=cit_rec_ci,
            citation_f1=cit_f1,
            abstention_accuracy=abstention_acc_ci,
            abstention_precision=abs_prec,
            abstention_recall=abs_rec,
            abstention_f1=abs_f1,
            answerable_coverage=coverage,
            invalid_citation_rate=invalid_rate,
            case_results=results,
        )
