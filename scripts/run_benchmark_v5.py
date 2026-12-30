#!/usr/bin/env python3
"""Run reproducible end-to-end evaluation on sealed benchmark-v5.

Compares:
1. `bm25-single-shot`: Raw BM25 + single-shot Generator (no abstention gate, no claim stripping)
2. `contextual-bm25-grounded`: Structural Contextual Retrieval + BM25 + Grounded Generator (abstention gate + verifier)
3. `contextual-agentic-crag`: Structural Contextual Retrieval + Bounded Agentic CRAG + Grounded Generator

Reports retrieval Recall@5 / MRR@5, end-to-end Faithfulness, Citation Precision/Recall/F1,
Abstention Accuracy/F1, latency p50/p95, paired bootstrap 95% CIs, and honest failure modes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evals.rag_eval import RAGEvalCase, RAGEvaluator, bootstrap_ci, paired_bootstrap_ci  # noqa: E402
from app.generation.generator import Generator  # noqa: E402
from app.generation.llm_client import LLMClient  # noqa: E402
from app.generation.verifier import ABSTENTION_RESPONSE  # noqa: E402
from app.ingestion.pipeline import IngestionPipeline  # noqa: E402
from app.retrieval.agentic import AgenticCRAGRetriever  # noqa: E402
from app.vector_store.bm25_store import BM25Store  # noqa: E402

CORPUS_DIR = ROOT / "docs" / "benchmark_v4" / "corpus" / "python_stdlib"
V5_DIR = ROOT / "docs" / "benchmark_v5"


class BM25OnlyRetriever:
    """Lightweight BM25 retriever normalizing scores to [0, 1] for CPU-fast evaluation."""

    def __init__(self, bm25_store: BM25Store) -> None:
        self.bm25_store = bm25_store

    def retrieve(self, query: str, top_k: int = 5, config=None) -> list[tuple[str, dict, float]]:
        raw = self.bm25_store.query(query, n_results=top_k)
        if not raw:
            return []
        # Scale BM25 scores into a smooth (0, 1) confidence range via score / (score + 10)
        return [(content, meta, round(score / (score + 10.0), 4)) for content, meta, score in raw]


def _source_recall_and_mrr(
    retrieved: list[tuple[str, dict, float]],
    expected_sources: list[str],
    top_k: int = 5,
) -> tuple[float, float]:
    if not expected_sources:
        return 1.0, 1.0
    expected_set = {s.lower() for s in expected_sources}
    seen_hits: set[str] = set()
    first_rank: int | None = None
    for rank, (_, meta, _) in enumerate(retrieved[:top_k], start=1):
        fname = str(meta.get("file_name", "")).lower()
        if fname in expected_set:
            seen_hits.add(fname)
            if first_rank is None:
                first_rank = rank
    recall = len(seen_hits) / len(expected_set)
    mrr = (1.0 / first_rank) if first_rank is not None else 0.0
    return recall, mrr


def _build_bm25_index(contextual_mode: str, work_dir: Path) -> BM25Store:
    pipeline = IngestionPipeline(chunk_size=1000, chunk_overlap=200, contextual_mode=contextual_mode)
    chunks = pipeline.process_directory(str(CORPUS_DIR))
    store = BM25Store(persist_dir=str(work_dir / f"bm25_{contextual_mode}"))
    store.add_chunks(chunks)
    return store


def _run_system(
    *,
    name: str,
    cases: list[dict[str, Any]],
    retriever: Any,
    generator: Generator | None,
    use_agentic: bool,
    top_k: int = 5,
) -> dict[str, Any]:
    rag_eval = RAGEvaluator()
    agentic = (
        AgenticCRAGRetriever(
            retriever,
            max_refinements=2,
            min_sufficient_score=0.35,
            min_ambiguous_score=0.18,
            min_sufficient_coverage=0.35,
            min_ambiguous_coverage=0.20,
        )
        if use_agentic
        else None
    )

    per_query_recall: list[float] = []
    per_query_mrr: list[float] = []
    single_hop_recalls: list[float] = []
    multi_hop_recalls: list[float] = []
    latencies_ms: list[float] = []
    rag_results = []
    failure_examples: list[dict[str, Any]] = []

    for case in cases:
        q = case["query"]
        qtype = case["query_type"]
        answerable = bool(case["answerable"])
        expected_sources = list(case.get("expected_sources") or [])

        t0 = time.perf_counter()
        agentic_abstain = False
        if agentic is not None:
            ares = agentic.retrieve(q, top_k=top_k)
            chunks = ares.results
            agentic_abstain = ares.abstain
        else:
            chunks = retriever.retrieve(q, top_k=top_k)
        ret_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(ret_ms)

        if answerable:
            rec, mrr = _source_recall_and_mrr(chunks, expected_sources, top_k=top_k)
            per_query_recall.append(rec)
            per_query_mrr.append(mrr)
            if qtype == "single_hop":
                single_hop_recalls.append(rec)
            elif qtype == "multi_hop":
                multi_hop_recalls.append(rec)
            if rec < 1.0:
                failure_examples.append(
                    {
                        "case_id": case["case_id"],
                        "type": f"retrieval_miss_{qtype}",
                        "query": q,
                        "expected": expected_sources,
                        "retrieved": [m.get("file_name") for _, m, _ in chunks[:top_k]],
                    }
                )

        if generator is not None:
            if agentic_abstain:
                gen_out = {
                    "final_answer": ABSTENTION_RESPONSE,
                    "retrieved_sources": [],
                    "abstained": True,
                }
            else:
                gen_out = generator.generate_answer(q, chunks)
            rag_case = RAGEvalCase(case_id=case["case_id"], query=q, answerable=answerable, query_type=qtype)
            res = rag_eval.evaluate_case(rag_case, gen_out, chunks)
            rag_results.append(res)
            if not res.abstention_correct:
                failure_examples.append(
                    {
                        "case_id": case["case_id"],
                        "type": "false_abstention" if answerable else "missed_abstention",
                        "query": q,
                        "abstained": res.abstained,
                    }
                )

    sorted_lat = sorted(latencies_ms) if latencies_ms else [0.0]
    summary: dict[str, Any] = {
        "system": name,
        "retrieval": {
            "recall_at_5": bootstrap_ci(per_query_recall).to_dict(),
            "mrr_at_5": bootstrap_ci(per_query_mrr).to_dict(),
            "single_hop_recall_at_5": bootstrap_ci(single_hop_recalls).to_dict(),
            "multi_hop_recall_at_5": bootstrap_ci(multi_hop_recalls).to_dict(),
            "p50_ms": round(sorted_lat[len(sorted_lat) // 2], 2),
            "p95_ms": round(sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))], 2),
        },
        "per_query_recall": per_query_recall,
        "per_query_mrr": per_query_mrr,
        "failure_examples": failure_examples[:8],
    }

    if rag_results:
        rag_summary = rag_eval.summarize(rag_results)
        summary["generation"] = rag_summary.to_dict()
        summary["per_query_abstention_correct"] = [1.0 if r.abstention_correct else 0.0 for r in rag_results]
        summary["per_query_faithfulness"] = [r.faithfulness for r in rag_results if r.answerable]

    return summary


def _format_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Sealed `benchmark-v5` Results (`{report['split']}` split)",
        "",
        f"- **Queries:** {report['query_count']} (natural-language: single-hop, multi-hop, unanswerable)",
        f"- **LLM Model:** `{report['llm_model']}` (`{report['llm_provider']}`)" if report["llm_enabled"] else "- **Mode:** Retrieval-only",
        "",
        "## Retrieval Performance (Answerable Queries)",
        "",
        "| System | Recall@5 (95% CI) | Single-Hop R@5 | Multi-Hop R@5 | MRR@5 | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["systems"]:
        r = s["retrieval"]
        rc = r["recall_at_5"]
        lines.append(
            f"| {s['system']} | {rc['mean']:.3f} [{rc['ci_low']:.3f}, {rc['ci_high']:.3f}] | "
            f"{r['single_hop_recall_at_5']['mean']:.3f} | {r['multi_hop_recall_at_5']['mean']:.3f} | "
            f"{r['mrr_at_5']['mean']:.3f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} |"
        )

    if report["llm_enabled"]:
        lines.extend(
            [
                "",
                "## End-to-End Grounded Generation & Abstention",
                "",
                "| System | Faithfulness | Citation F1 | Abstention Acc (95% CI) | Abstention F1 | Answerable Coverage | Invalid Cit. Rate |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in report["systems"]:
            g = s["generation"]
            ab = g["abstention_accuracy"]
            lines.append(
                f"| {s['system']} | {g['faithfulness']['mean']:.3f} | {g['citation_f1']:.3f} | "
                f"{ab['mean']:.3f} [{ab['ci_low']:.3f}, {ab['ci_high']:.3f}] | "
                f"{g['abstention_f1']:.3f} | {g['answerable_coverage']:.3f} | {g['invalid_citation_rate']:.3f} |"
            )

    if report["paired_deltas"]:
        lines.extend(
            [
                "",
                "## Paired Bootstrap 95% CIs vs. `bm25-single-shot`",
                "",
                "| Candidate | Metric | Observed Delta | 95% CI | Crosses Zero |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for comp in report["paired_deltas"]:
            d = comp["delta"]
            crosses = d["ci_low"] <= 0.0 <= d["ci_high"]
            lines.append(
                f"| {comp['candidate']} | {comp['metric']} | {d['mean']:+.4f} | "
                f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] | {crosses} |"
            )

    lines.extend(["", "## Honest Failure Modes Observed", ""])
    for s in report["systems"]:
        lines.append(f"### `{s['system']}`")
        if not s["failure_examples"]:
            lines.append("- No failure examples recorded.")
        else:
            for ex in s["failure_examples"][:4]:
                lines.append(f"- `{ex['case_id']}` ({ex['type']}): {ex['query']}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sealed benchmark-v5 evaluation.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--model", default="google/gemini-3.5-flash-lite")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    cases_path = V5_DIR / f"{args.split}.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    llm_enabled = (not args.skip_generation) and (
        args.provider == "ollama" or bool(os.environ.get("OPENROUTER_API_KEY") or os.environ.get("LLM_API_KEY"))
    )

    llm_client = (
        LLMClient(
            provider=args.provider,
            model=args.model,
            cache_dir=ROOT / "storage" / "llm_cache",
            cache_enabled=True,
        )
        if llm_enabled
        else None
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        bm25_raw = _build_bm25_index("none", tmp_path)
        bm25_ctx = _build_bm25_index("structural", tmp_path)

        ret_raw = BM25OnlyRetriever(bm25_raw)
        ret_ctx = BM25OnlyRetriever(bm25_ctx)

        gen_baseline = (
            Generator(
                model_name=args.model,
                provider=args.provider,
                llm_client=llm_client,
                abstention_enabled=False,
                verify_citations=True,
                strip_unsupported=False,
            )
            if llm_enabled
            else None
        )
        gen_grounded = (
            Generator(
                model_name=args.model,
                provider=args.provider,
                llm_client=llm_client,
                abstention_enabled=True,
                abstention_min_score=0.30,
                abstention_min_overlap=0.25,
                verify_citations=True,
                strip_unsupported=True,
            )
            if llm_enabled
            else None
        )

        sys_base = _run_system(
            name="bm25-single-shot",
            cases=cases,
            retriever=ret_raw,
            generator=gen_baseline,
            use_agentic=False,
            top_k=args.top_k,
        )
        sys_ctx = _run_system(
            name="contextual-bm25-grounded",
            cases=cases,
            retriever=ret_ctx,
            generator=gen_grounded,
            use_agentic=False,
            top_k=args.top_k,
        )
        sys_agentic = _run_system(
            name="contextual-agentic-crag",
            cases=cases,
            retriever=ret_ctx,
            generator=gen_grounded,
            use_agentic=True,
            top_k=args.top_k,
        )

    systems = [sys_base, sys_ctx, sys_agentic]
    paired_deltas: list[dict[str, Any]] = []
    for cand in (sys_ctx, sys_agentic):
        paired_deltas.append(
            {
                "candidate": cand["system"],
                "metric": "recall_at_5",
                "delta": paired_bootstrap_ci(sys_base["per_query_recall"], cand["per_query_recall"]).to_dict(),
            }
        )
        paired_deltas.append(
            {
                "candidate": cand["system"],
                "metric": "mrr_at_5",
                "delta": paired_bootstrap_ci(sys_base["per_query_mrr"], cand["per_query_mrr"]).to_dict(),
            }
        )
        if llm_enabled:
            paired_deltas.append(
                {
                    "candidate": cand["system"],
                    "metric": "abstention_accuracy",
                    "delta": paired_bootstrap_ci(
                        sys_base["per_query_abstention_correct"], cand["per_query_abstention_correct"]
                    ).to_dict(),
                }
            )

    clean_systems = []
    for s in systems:
        clean_systems.append({k: v for k, v in s.items() if not k.startswith("per_query_")})

    report = {
        "benchmark": "benchmark-v5",
        "split": args.split,
        "query_count": len(cases),
        "llm_enabled": llm_enabled,
        "llm_provider": args.provider if llm_enabled else None,
        "llm_model": args.model if llm_enabled else None,
        "systems": clean_systems,
        "paired_deltas": paired_deltas,
    }

    out_json = V5_DIR / f"results_{args.split}.json"
    out_md = V5_DIR / f"results_{args.split}.md"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(_format_markdown(report), encoding="utf-8")
    print(_format_markdown(report))


if __name__ == "__main__":
    main()
