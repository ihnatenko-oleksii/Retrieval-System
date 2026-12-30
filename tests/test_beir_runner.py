"""Unit tests for the public BEIR benchmark runner."""

from __future__ import annotations

import json

import pytest

from app.evals.beir_runner import (
    InMemoryBEIRIndex,
    compare_beir_systems,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_recall_at_k,
    evaluate_beir_rankings,
    format_beir_markdown,
    load_beir_dataset,
)


def _create_mini_beir(tmp_path):
    (tmp_path / "qrels").mkdir()
    corpus = [
        {"_id": "d1", "title": "Vitamin D", "text": "Vitamin D supplementation reduces respiratory infections."},
        {"_id": "d2", "title": "Aspirin", "text": "Low-dose aspirin prevents cardiovascular events in high-risk adults."},
        {"_id": "d3", "title": "Sleep", "text": "Chronic sleep deprivation impairs prefrontal cortex memory consolidation."},
        {"_id": "d4", "title": "Coffee", "text": "Moderate coffee intake is associated with lower type 2 diabetes risk."},
    ]
    queries = [
        {"_id": "q1", "text": "Does vitamin D reduce respiratory infections?"},
        {"_id": "q2", "text": "How does sleep deprivation affect memory consolidation?"},
    ]
    with (tmp_path / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for row in corpus:
            f.write(json.dumps(row) + "\n")
    with (tmp_path / "queries.jsonl").open("w", encoding="utf-8") as f:
        for row in queries:
            f.write(json.dumps(row) + "\n")
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td3\t1\n",
        encoding="utf-8",
    )
    return tmp_path


class TestBEIRMetricsAndRunner:
    def test_ir_metric_calculations(self):
        rel = {"d1": 1, "d2": 1}
        assert compute_ndcg_at_k(["d1", "d2"], rel, k=10) == pytest.approx(1.0)
        assert compute_mrr_at_k(["d9", "d1"], rel, k=10) == pytest.approx(0.5)
        assert compute_recall_at_k(["d1", "d9"], rel, k=10) == pytest.approx(0.5)

    def test_load_evaluate_and_format_markdown(self, tmp_path):
        ds_dir = _create_mini_beir(tmp_path)
        ds = load_beir_dataset(ds_dir, split="test", name="mini-scifact")
        index = InMemoryBEIRIndex(ds)

        bm25 = evaluate_beir_rankings(
            ds,
            system_name="bm25",
            retrieve_fn=lambda q, k: [m["chunk_id"] for _, m, _ in index.search_bm25(q, top_k=k)],
        )
        oracle = evaluate_beir_rankings(
            ds,
            system_name="oracle",
            retrieve_fn=lambda q, k: ["d1"] if "vitamin" in q.lower() else ["d3"],
        )

        assert bm25.ndcg_at_10.mean == pytest.approx(1.0)
        assert oracle.mrr_at_10.mean == pytest.approx(1.0)

        report = compare_beir_systems(bm25, [oracle])
        md = format_beir_markdown(report)
        assert "mini-scifact" in md
        assert "oracle vs bm25" in md
