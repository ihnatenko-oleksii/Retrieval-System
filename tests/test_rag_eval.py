"""Unit tests for Phase 2 end-to-end RAG evaluation metrics and bootstrap CIs."""

from __future__ import annotations

import pytest

from app.evals.rag_eval import RAGEvalCase, RAGEvaluator, bootstrap_ci, paired_bootstrap_ci
from app.generation.verifier import ABSTENTION_RESPONSE
from tests.conftest import make_meta


class TestBootstrapCIs:
    def test_bootstrap_ci_bounds_bracket_mean(self):
        ci = bootstrap_ci([0.2, 0.5, 0.8, 0.9, 1.0], n_resamples=500, seed=7)
        assert ci.n == 5
        assert ci.ci_low <= ci.mean <= ci.ci_high

    def test_paired_bootstrap_ci_detects_positive_gain(self):
        base = [0.2, 0.3, 0.4, 0.2, 0.3]
        cand = [0.8, 0.9, 0.8, 0.7, 0.9]
        ci = paired_bootstrap_ci(base, cand, n_resamples=500, seed=7)
        assert ci.mean > 0.4
        assert ci.ci_low > 0.0

    def test_paired_bootstrap_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="equal length"):
            paired_bootstrap_ci([0.1, 0.2], [0.1])


class TestRAGEvaluator:
    def test_summarizes_faithfulness_citations_and_abstention(self):
        evaluator = RAGEvaluator()
        chunks_ans = [("json.loads parses a JSON string into Python objects.", make_meta("json.md", 0), 0.9)]
        chunks_unans = [("unrelated text about gardening", make_meta("garden.md", 0), 0.1)]

        c1 = RAGEvalCase(case_id="q1", query="What does json.loads do?", answerable=True)
        c2 = RAGEvalCase(case_id="q2", query="What is the capital of Atlantis?", answerable=False)
        c3 = RAGEvalCase(case_id="q3", query="What is the Mars tax rate?", answerable=False)

        r1 = evaluator.evaluate_case(
            c1,
            {"final_answer": "json.loads parses a JSON string into Python objects [1]."},
            chunks_ans,
        )
        r2 = evaluator.evaluate_case(
            c2,
            {"final_answer": ABSTENTION_RESPONSE},
            chunks_unans,
        )
        r3 = evaluator.evaluate_case(
            c3,
            {"final_answer": "The Mars tax rate is 15 percent [1]."},
            chunks_unans,
        )

        summary = evaluator.summarize([r1, r2, r3])
        assert summary.total_cases == 3
        assert summary.answerable_cases == 1
        assert summary.unanswerable_cases == 2
        assert summary.faithfulness.mean == pytest.approx(1.0)
        assert summary.citation_precision.mean == pytest.approx(1.0)
        assert summary.citation_recall.mean == pytest.approx(1.0)
        assert summary.citation_f1 == pytest.approx(1.0)
        # 2 of 3 abstention decisions correct (q1 answered, q2 abstained, q3 failed to abstain)
        assert summary.abstention_accuracy.mean == pytest.approx(2 / 3)
        assert summary.abstention_precision == pytest.approx(1.0)
        assert summary.abstention_recall == pytest.approx(0.5)
        assert summary.answerable_coverage == pytest.approx(1.0)
