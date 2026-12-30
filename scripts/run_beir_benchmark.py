#!/usr/bin/env python3
"""CLI script to run reproducible public BEIR benchmarks (e.g. SciFact, NFCorpus)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.embeddings.embedder import get_embedding_function  # noqa: E402
from app.evals.beir_runner import (  # noqa: E402
    InMemoryBEIRIndex,
    compare_beir_systems,
    download_beir_dataset,
    evaluate_beir_rankings,
    format_beir_markdown,
    load_beir_dataset,
)
from app.retrieval.reranker import Reranker  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible public BEIR benchmarks.")
    parser.add_argument("--dataset", default="scifact", help="BEIR dataset name (e.g., scifact, nfcorpus)")
    parser.add_argument("--cache-dir", default="./storage/beir", help="Directory for cached BEIR archives")
    parser.add_argument("--embedding-model", default=None, help="Optional HF embedding model for dense/hybrid runs")
    parser.add_argument("--reranker-model", default=None, help="Optional reranker model (CrossEncoder/ColBERT/FlashRank)")
    parser.add_argument("--max-queries", type=int, default=None, help="Optional cap on test queries for smoke runs")
    parser.add_argument("--batch-size", type=int, default=16, help="Document encoding batch size (16 is safe on T4 GPU)")
    parser.add_argument("--out-dir", default="./docs/beir_results", help="Output directory for JSON/Markdown reports")
    args = parser.parse_args()

    dataset_dir = download_beir_dataset(args.dataset, cache_dir=args.cache_dir)
    dataset = load_beir_dataset(dataset_dir, split="test", name=args.dataset)

    ef = get_embedding_function(args.embedding_model) if args.embedding_model else None
    index = InMemoryBEIRIndex(dataset, embedding_function=ef, batch_size=args.batch_size)

    bm25_res = evaluate_beir_rankings(
        dataset,
        system_name="bm25",
        retrieve_fn=lambda q, k: [m["chunk_id"] for _, m, _ in index.search_bm25(q, top_k=k)],
        max_queries=args.max_queries,
    )

    candidates = []
    if ef is not None:
        dense_res = evaluate_beir_rankings(
            dataset,
            system_name=f"dense::{args.embedding_model}",
            retrieve_fn=lambda q, k: [m["chunk_id"] for _, m, _ in index.search_dense(q, top_k=k)],
            max_queries=args.max_queries,
        )
        hybrid_res = evaluate_beir_rankings(
            dataset,
            system_name=f"hybrid-0.7-0.3::{args.embedding_model}",
            retrieve_fn=lambda q, k: index.search_hybrid(q, top_k=k),
            max_queries=args.max_queries,
        )
        candidates.extend([dense_res, hybrid_res])

        if args.reranker_model:
            reranker = Reranker(model_name=args.reranker_model, force_load=True)
            rerank_res = evaluate_beir_rankings(
                dataset,
                system_name=f"hybrid+rerank::{args.reranker_model}",
                retrieve_fn=lambda q, k: index.search_hybrid(q, top_k=k, reranker=reranker),
                max_queries=args.max_queries,
            )
            candidates.append(rerank_res)

    report = compare_beir_systems(bm25_res, candidates)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.dataset}_results.json"
    md_path = out_dir / f"{args.dataset}_results.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(format_beir_markdown(report), encoding="utf-8")
    print(format_beir_markdown(report))


if __name__ == "__main__":
    main()
