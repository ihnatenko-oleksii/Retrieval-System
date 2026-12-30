"""Reproducible public BEIR benchmark runner (e.g., SciFact, NFCorpus).

Downloads standard UKP BEIR zip archives on demand, parses corpus/queries/qrels,
computes standard IR metrics (nDCG@10, MRR@10, Recall@10, p50/p95 latency),
and reports paired bootstrap 95% CIs against a BM25 baseline.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from app.evals.rag_eval import BootstrapCI, bootstrap_ci, paired_bootstrap_ci
from app.retrieval.fusion import fuse_results

logger = logging.getLogger(__name__)

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


@dataclass
class BEIRDataset:
    name: str
    corpus: dict[str, dict[str, str]]  # doc_id -> {"title": ..., "text": ...}
    queries: dict[str, str]  # query_id -> text
    qrels: dict[str, dict[str, int]]  # query_id -> {doc_id: relevance_grade}


@dataclass
class BEIRSystemResult:
    system_name: str
    dataset: str
    ndcg_at_10: BootstrapCI
    mrr_at_10: BootstrapCI
    recall_at_10: BootstrapCI
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    per_query_ndcg: list[float]
    per_query_mrr: list[float]
    per_query_recall: list[float]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "dataset": self.dataset,
            "ndcg_at_10": self.ndcg_at_10.to_dict(),
            "mrr_at_10": self.mrr_at_10.to_dict(),
            "recall_at_10": self.recall_at_10.to_dict(),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
        }


def download_beir_dataset(dataset_name: str, cache_dir: str | Path = "./storage/beir") -> Path:
    """Download and extract a public BEIR dataset archive if not already cached."""
    root = Path(cache_dir)
    dataset_dir = root / dataset_name
    if (dataset_dir / "corpus.jsonl").exists() and (dataset_dir / "queries.jsonl").exists():
        return dataset_dir

    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / f"{dataset_name}.zip"
    url = f"{BEIR_BASE_URL}/{dataset_name}.zip"
    logger.info("Downloading BEIR dataset '%s' from %s ...", dataset_name, url)
    with httpx.Client(timeout=120.0, follow_redirects=True) as client, client.stream("GET", url) as resp:
        resp.raise_for_status()
        with zip_path.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=65536):
                f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)
    zip_path.unlink(missing_ok=True)
    return dataset_dir


def load_beir_dataset(dataset_dir: str | Path, *, split: str = "test", name: str | None = None) -> BEIRDataset:
    """Load a BEIR dataset directory containing corpus.jsonl, queries.jsonl, and qrels/<split>.tsv."""
    path = Path(dataset_dir)
    corpus: dict[str, dict[str, str]] = {}
    with (path / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = str(row["_id"])
            corpus[doc_id] = {"title": str(row.get("title", "")), "text": str(row.get("text", ""))}

    queries: dict[str, str] = {}
    with (path / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            queries[str(row["_id"])] = str(row.get("text", ""))

    qrels: dict[str, dict[str, int]] = {}
    qrels_path = path / "qrels" / f"{split}.tsv"
    with qrels_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if header and header[0].lower() != "query-id":
            # No header row; parse first line as data
            qid, did, score = str(header[0]), str(header[1]), int(float(header[2]))
            if score > 0:
                qrels.setdefault(qid, {})[did] = score
        for row in reader:
            if len(row) < 3:
                continue
            qid, did, score = str(row[0]), str(row[1]), int(float(row[2]))
            if score > 0:
                qrels.setdefault(qid, {})[did] = score

    return BEIRDataset(name=name or path.name, corpus=corpus, queries=queries, qrels=qrels)


def compute_ndcg_at_k(ranked_doc_ids: list[str], relevant: dict[str, int], k: int = 10) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        gain = relevant.get(doc_id, 0)
        if gain > 0:
            dcg += (2**gain - 1) / math.log2(rank + 1)
    ideal_gains = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum((2**gain - 1) / math.log2(rank + 1) for rank, gain in enumerate(ideal_gains, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def compute_mrr_at_k(ranked_doc_ids: list[str], relevant: dict[str, int], k: int = 10) -> float:
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if relevant.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def compute_recall_at_k(ranked_doc_ids: list[str], relevant: dict[str, int], k: int = 10) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_doc_ids[:k] if relevant.get(doc_id, 0) > 0)
    return hits / len(relevant)


def _tokenize_beir(text: str) -> list[str]:
    import re

    return [t for t in re.findall(r"\w+", (text or "").lower()) if len(t) > 1]


def evaluate_beir_rankings(
    dataset: BEIRDataset,
    *,
    system_name: str,
    retrieve_fn,
    top_k: int = 10,
    max_queries: int | None = None,
) -> BEIRSystemResult:
    """Evaluate any `(query_text, top_k) -> list[str]` doc-ID retriever on a BEIR dataset."""
    eval_qids = [qid for qid in sorted(dataset.qrels) if qid in dataset.queries]
    if max_queries is not None:
        eval_qids = eval_qids[:max_queries]

    ndcgs: list[float] = []
    mrrs: list[float] = []
    recalls: list[float] = []
    latencies: list[float] = []

    for qid in eval_qids:
        query_text = dataset.queries[qid]
        relevant = dataset.qrels[qid]
        t0 = time.perf_counter()
        ranked_ids = retrieve_fn(query_text, top_k)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        ndcgs.append(compute_ndcg_at_k(ranked_ids, relevant, k=top_k))
        mrrs.append(compute_mrr_at_k(ranked_ids, relevant, k=top_k))
        recalls.append(compute_recall_at_k(ranked_ids, relevant, k=top_k))

    sorted_lat = sorted(latencies) if latencies else [0.0]
    p50 = sorted_lat[len(sorted_lat) // 2]
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]

    return BEIRSystemResult(
        system_name=system_name,
        dataset=dataset.name,
        ndcg_at_10=bootstrap_ci(ndcgs),
        mrr_at_10=bootstrap_ci(mrrs),
        recall_at_10=bootstrap_ci(recalls),
        mean_latency_ms=sum(sorted_lat) / len(sorted_lat),
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        per_query_ndcg=ndcgs,
        per_query_mrr=mrrs,
        per_query_recall=recalls,
    )


class InMemoryBEIRIndex:
    """Fast in-memory BM25 + optional dense/hybrid/reranked index for BEIR evaluation."""

    def __init__(
        self,
        dataset: BEIRDataset,
        *,
        embedding_function: Any | None = None,
        batch_size: int = 16,
    ) -> None:
        self.doc_ids = list(dataset.corpus.keys())
        self.doc_texts = [
            f"{dataset.corpus[did]['title']}\n{dataset.corpus[did]['text']}".strip() for did in self.doc_ids
        ]
        self.bm25 = BM25Okapi([_tokenize_beir(text) for text in self.doc_texts])
        self.embedding_function = embedding_function
        self.doc_matrix: np.ndarray | None = None

        if embedding_function is not None:
            vectors: list[list[float]] = []
            total = len(self.doc_texts)
            device = getattr(embedding_function, "device", "unknown")
            print(f"[BEIR] Encoding {total} documents on device={device} (batch_size={batch_size})...", flush=True)
            t0 = time.perf_counter()
            for start in range(0, total, batch_size):
                vectors.extend(embedding_function(self.doc_texts[start : start + batch_size]))
                done = min(start + batch_size, total)
                if done == total or done % (batch_size * 20) == 0:
                    elapsed = time.perf_counter() - t0
                    print(f"[BEIR] Encoded {done}/{total} docs ({elapsed:.1f}s)", flush=True)
            mat = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            self.doc_matrix = mat / norms

    def search_bm25(self, query: str, top_k: int = 10) -> list[tuple[str, dict, float]]:
        tokens = _tokenize_beir(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [
            (self.doc_texts[i], {"chunk_id": self.doc_ids[i]}, float(scores[i]))
            for i in top_idx
            if scores[i] > 0
        ]

    def search_dense(self, query: str, top_k: int = 10) -> list[tuple[str, dict, float]]:
        if self.embedding_function is None or self.doc_matrix is None:
            return []
        q_vec = np.asarray(self.embedding_function.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm
        sims = self.doc_matrix @ q_vec
        top_idx = np.argsort(sims)[::-1][:top_k]
        # Convert similarity to cosine distance (lower = better) to match ChromaDB convention
        return [(self.doc_texts[i], {"chunk_id": self.doc_ids[i]}, float(1.0 - sims[i])) for i in top_idx]

    def search_hybrid(
        self,
        query: str,
        *,
        top_k: int = 10,
        candidate_depth: int = 50,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        reranker: Any | None = None,
    ) -> list[str]:
        depth = max(top_k, candidate_depth)
        dense = self.search_dense(query, top_k=depth) if dense_weight > 0 else []
        sparse = self.search_bm25(query, top_k=depth) if sparse_weight > 0 else []
        fused = fuse_results(
            dense,
            sparse,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            strategy="weighted_linear",
            rrf_k=60,
        )
        candidates = [(c, m, float(s)) for c, m, s in fused[:depth]]
        if reranker is not None:
            candidates = reranker.rerank(query, candidates, top_n=top_k, enabled=True)
        return [str(meta["chunk_id"]) for _, meta, _ in candidates[:top_k]]


def compare_beir_systems(
    baseline: BEIRSystemResult,
    candidates: list[BEIRSystemResult],
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CIs for every candidate vs. the baseline."""
    comparisons = []
    for cand in candidates:
        ndcg_delta = paired_bootstrap_ci(baseline.per_query_ndcg, cand.per_query_ndcg)
        mrr_delta = paired_bootstrap_ci(baseline.per_query_mrr, cand.per_query_mrr)
        recall_delta = paired_bootstrap_ci(baseline.per_query_recall, cand.per_query_recall)
        comparisons.append(
            {
                "candidate": cand.system_name,
                "baseline": baseline.system_name,
                "ndcg_at_10_delta": ndcg_delta.to_dict(),
                "mrr_at_10_delta": mrr_delta.to_dict(),
                "recall_at_10_delta": recall_delta.to_dict(),
                "ndcg_crosses_zero": ndcg_delta.ci_low <= 0.0 <= ndcg_delta.ci_high,
            }
        )
    return {
        "dataset": baseline.dataset,
        "systems": [baseline.to_summary_dict(), *[c.to_summary_dict() for c in candidates]],
        "paired_comparisons": comparisons,
    }


def format_beir_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Public BEIR Benchmark — `{report['dataset']}`",
        "",
        "## Quality vs. Latency Frontier",
        "",
        "| System | nDCG@10 (95% CI) | MRR@10 | Recall@10 | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sys_row in report["systems"]:
        ndcg = sys_row["ndcg_at_10"]
        lines.append(
            f"| {sys_row['system_name']} | "
            f"{ndcg['mean']:.4f} [{ndcg['ci_low']:.4f}, {ndcg['ci_high']:.4f}] | "
            f"{sys_row['mrr_at_10']['mean']:.4f} | "
            f"{sys_row['recall_at_10']['mean']:.4f} | "
            f"{sys_row['p50_latency_ms']:.1f} | "
            f"{sys_row['p95_latency_ms']:.1f} |"
        )
    if report["paired_comparisons"]:
        lines.extend(
            [
                "",
                "## Paired Bootstrap 95% CIs vs. Baseline",
                "",
                "| Comparison | nDCG@10 Delta | 95% CI | Crosses Zero |",
                "|---|---:|---:|---:|",
            ]
        )
        for comp in report["paired_comparisons"]:
            d = comp["ndcg_at_10_delta"]
            lines.append(
                f"| {comp['candidate']} vs {comp['baseline']} | "
                f"{d['mean']:+.4f} | [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] | "
                f"{comp['ndcg_crosses_zero']} |"
            )
    return "\n".join(lines) + "\n"
