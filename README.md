# Retrieval System

Production-grade, local-first RAG engine combining **Qwen3 / EmbeddingGemma 2 + BM25 hybrid retrieval**, **Contextual Retrieval**, **Bounded Agentic / Corrective RAG (CRAG)**, **Verified Grounded Generation with Confidence-Gated Abstention**, **Incremental SHA-256 Ingestion**, and exposure via **CLI, FastAPI (with SSE streaming), Gradio UI, and MCP Server**.

[![CI](https://github.com/ihnatenko-oleksii/Retrieval-System/actions/workflows/ci.yml/badge.svg)](https://github.com/ihnatenko-oleksii/Retrieval-System/actions/workflows/ci.yml)

---

## Architecture (2026)

```mermaid
flowchart LR
    D["Documents"] --> SHA["Incremental SHA-256\nSync Manifest"]
    SHA --> CH["Chunking + Optional\nContextual Retrieval"]
    CH --> VE["Dense Index\n(Qwen3 / EmbeddingGemma 2)"]
    CH --> BM["BM25 Lexical Index"]
    Q["Query"] --> RT{"Simple vs.\nMulti-Hop?"}
    RT -->|Simple| HYB["Hybrid Retrieval\n0.7 Dense / 0.3 BM25"]
    RT -->|Multi-Hop| CRAG["Bounded Agentic CRAG\nDecompose + Parallel RRF\n+ <=2 Refinements"]
    VE --> HYB
    BM --> HYB
    HYB --> RR["Optional Reranker\n(CrossEncoder / FlashRank / ColBERT)"]
    CRAG --> RR
    RR --> GATE{"Confidence\nAbstention Gate"}
    GATE -->|Insufficient| ABS["Clean Abstention"]
    GATE -->|Sufficient| LLM["Unified LLMClient\n(Ollama / OpenRouter / Gemini / Groq)\nRetry + JSON Disk Cache"]
    LLM --> VER["Post-Generation\nClaim & Citation Verifier"]
    VER --> OUT["Grounded Answer + Citations\n(CLI / FastAPI SSE / MCP)"]
```

See [docs/architecture.md](docs/architecture.md) for module boundaries (`app/` core vs. isolated `experiments/`).

---

## Benchmarks & Empirical Results

### 1. Frozen `benchmark-v4` Retrieval Validation (125 queries, 50 stdlib docs)

Evaluated after the architecture was frozen (paired bootstrap 95% CIs; `docs/benchmark_v4/` preserved untouched):

| System | Recall@5 | MRR | nDCG | Delta nDCG vs. E5 (95% CI) |
|---|---:|---:|---:|---:|
| Original E5 dense | 0.784 | 0.630 | 0.636 | — |
| **Qwen3-Embedding-0.6B + BM25 (0.7/0.3)** | **0.936** | **0.812** | **0.808** | **+0.172 [+0.108, +0.237]** (+27.0% rel.) |

See [full methodology & CIs](docs/retrieval_results/phase5_final_results.md) and [sealed manifest](docs/benchmark_v4/manifest.json).

### 2. Sealed `benchmark-v5` End-to-End RAG & Abstention (36 natural-language queries)

Module-disjoint dev/test split (`docs/benchmark_v5/manifest.json`) with **zero template artifacts**, covering **14 single-hop**, **12 multi-hop**, and **10 unanswerable** queries evaluated end-to-end using OpenRouter's free tier (`liquid/lfm-3-1.7b:free`):

| System | Overall R@5 (95% CI) | Multi-Hop R@5 | Faithfulness | Citation F1 | Abstention Acc (95% CI) | Abstention F1 | Invalid Cit. Rate | Ret. p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25-single-shot` | 0.885 [0.808, 0.962] | 0.750 | 0.882 | 0.587 | 0.861 [0.750, 0.972] | 0.800 | 0.000 | 11.0 / 20.7 |
| `contextual-bm25-grounded` | 0.865 [0.788, 0.942] | 0.708 | **0.899** | **0.625** | 0.722 [0.556, 0.861] | 0.545 | 0.050 | 12.2 / 20.1 |
| **`contextual-agentic-crag`** | **0.942 [0.865, 1.000]** | **0.875** | 0.890 | 0.623 | **0.917 [0.806, 1.000]** | **0.870** | **0.000** | 14.8 / 35.3 |

- **Key finding:** Bounded Agentic CRAG lifted **Multi-Hop Recall@5 from 0.750 → 0.875 (+12.5 pts)**, overall Recall@5 to **0.942**, and **Abstention Accuracy to 0.917** (`Abstention F1 = 0.870`, `Answerable Coverage = 0.885`, `0.000` invalid citations) even with a free 1.7B model.
- **Honest failure modes:** On CPU-only BM25 runs, fine-grained parameter questions (e.g., `asyncio.gather(..., return_exceptions=True)`, `tempfile.NamedTemporaryFile(delete=True)`) occasionally missed the exact subsection chunk in top-5, causing conservative abstentions; free-tier upstream 429s also occurred during bursty runs (mitigated by exponential backoff and JSON disk caching). See [docs/benchmark_v5/results_test.md](docs/benchmark_v5/results_test.md).

### 3. Public BEIR Benchmarks (`SciFact` & `NFCorpus`) — Quality vs. Latency Pareto

Reproducible public IR results computed with `scripts/run_beir_benchmark.py` (full official test splits, paired bootstrap 95% CIs; GPU runs on Google Colab T4 via [notebooks/benchmark_colab.ipynb](notebooks/benchmark_colab.ipynb)):

| Dataset | Queries | System | nDCG@10 (95% CI) | MRR@10 | Recall@10 | p50 / p95 ms | Delta vs. BM25 (95% CI) |
|---|---:|---|---:|---:|---:|---:|---:|
| **BEIR SciFact** | 300 | `bm25` | 0.6540 [0.6091, 0.6994] | 0.6176 | 0.7857 | 16.2 / 32.3 | — |
| **BEIR SciFact** | 300 | `dense::google/embeddinggemma-300m` | 0.7861 [0.7498, 0.8219] | 0.7485 | 0.9239 | 75.0 / 150.7 | +0.1321 [+0.0933, +0.1726] |
| **BEIR SciFact** | 300 | **`hybrid-0.7-0.3::embeddinggemma-300m`** | **0.7932 [0.7571, 0.8278]** | **0.7570** | **0.9252** | **103.9 / 192.1** | **+0.1392 [+0.1055, +0.1749] (+21.3%)** |
| **BEIR SciFact** | 300 | `hybrid+rerank::ms-marco-MiniLM-L-6-v2` | 0.6985 [0.6548, 0.7419] | 0.6649 | 0.8339 | 456.7 / 553.6 | +0.0446 *(4.4× slower, regressed)* |
| **BEIR NFCorpus** | 323 | `bm25` | 0.3052 [0.2711, 0.3400] | 0.5117 | 0.1449 | 2.6 / 8.0 | — |
| **BEIR NFCorpus** | 323 | `dense::google/embeddinggemma-300m` | 0.3925 [0.3569, 0.4297] | 0.5952 | 0.1974 | 74.9 / 148.5 | +0.0873 [+0.0635, +0.1112] |
| **BEIR NFCorpus** | 323 | **`hybrid-0.7-0.3::embeddinggemma-300m`** | **0.3977 [0.3613, 0.4347]** | **0.6115** | **0.1976** | **82.5 / 157.9** | **+0.0925 [+0.0727, +0.1145] (+30.3%)** |

- **Pareto finding:** Across two public zero-shot BEIR domains, `EmbeddingGemma-300m + BM25 (0.7/0.3)` beats both BM25 and dense-only on every metric: **+21.3% nDCG@10** on `SciFact` (`0.7932`, Recall@10 `0.9252`) and **+30.3% nDCG@10 / +36.4% Recall@10** on `NFCorpus` (`0.3977`), while empirically proving that adding a generic MS-MARCO MiniLM cross-encoder degrades `SciFact` nDCG@10 by **-9.5 pts** at **4.4× latency**. See [scifact_embeddinggemma_t4.md](docs/beir_results/scifact_embeddinggemma_t4.md) and [nfcorpus_embeddinggemma_t4.md](docs/beir_results/nfcorpus_embeddinggemma_t4.md).

---

## Key Capabilities

- **Incremental SHA-256 Ingestion (`app/ingestion/pipeline.py`):** Tracks file hashes and chunk IDs in a manifest; skips unchanged files, replaces modified files, and prunes deleted files from both ChromaDB and BM25.
- **Contextual Retrieval (`app/chunking/contextual.py`):** Zero-cost structural breadcrumbs (`[Document | Section]`) and optional Anthropic-style LLM situational context prefixes cached per chunk.
- **Modern Retrieval & Reranking (`app/embeddings/embedder.py`, `app/retrieval/reranker.py`):** First-class support for `Qwen/Qwen3-Embedding-0.6B`, `google/embeddinggemma-300m` / EmbeddingGemma 2 (with Matryoshka truncation), `CrossEncoder`, `FlashRank` ONNX, and `ColBERT MaxSim` (`answerai-colbert-small-v1`).
- **Bounded Agentic / Corrective RAG (`app/retrieval/agentic.py`):** Keeps simple queries single-shot, decomposes multi-hop queries into parallel sub-queries, grades evidence sufficiency, caps refinements at ≤2 rounds, and emits per-stage latency telemetry.
- **Verified Grounded Generation (`app/generation/verifier.py`, `app/generation/llm_client.py`):** Confidence-gated abstention, post-generation claim & `[n]` citation verification, and a unified `LLMClient` supporting local **Ollama** (default) plus **OpenRouter**, **Google AI Studio (Gemini)**, and **Groq** with exponential backoff on 429s and deterministic JSON disk caching.
- **MCP Server (`main.py mcp`):** Exposes `search_knowledge_base`, `get_passage`, and `ingest_directory` over standard MCP JSON-RPC 2.0 stdio.
- **FastAPI v2 (`app/api/endpoints.py`):** `/retrieve`, `/ask`, `/ask/stream` (SSE with sources, tokens, and final verification metadata), `/ingest`, and `/health` with structured latency/trace logging.

---

## Quick Start

```bash
uv sync
cp .env.example .env

# Incremental SHA-256 ingest into ChromaDB + BM25 (use --full to force rebuild)
uv run main.py ingest "./data"

# Ask with grounded citations & verification
uv run main.py ask "How does asyncio.gather handle exceptions?"

# Start FastAPI (/retrieve, /ask, /ask/stream SSE)
uv run main.py api

# Start MCP stdio server for AI coding assistants (Claude Code, Cursor, etc.)
uv run main.py mcp

# Start Gradio UI
uv run main.py ui
```

### MCP Client Configuration Example

```json
{
  "mcpServers": {
    "retrieval-system": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/Retrieval-System", "main.py", "mcp"]
    }
  }
}
```

### Quality Gates

```bash
uv run ruff check .
uv run pytest
```

The repository ships with **249 passing offline unit tests** and Ruff CI.

---

## Project Documentation

- [docs/architecture.md](docs/architecture.md) — 2026 architecture, request flow, and module boundaries
- [docs/benchmark_v5/results_test.md](docs/benchmark_v5/results_test.md) — sealed end-to-end RAG & abstention evaluation
- [docs/beir_results/scifact_results.md](docs/beir_results/scifact_results.md) & [nfcorpus_results.md](docs/beir_results/nfcorpus_results.md) — public BEIR baselines
- [docs/retrieval_results/phase5_final_results.md](docs/retrieval_results/phase5_final_results.md) — preserved frozen `benchmark-v4` final report
- [notebooks/benchmark_colab.ipynb](notebooks/benchmark_colab.ipynb) — 1-click Google Colab T4 GPU Pareto benchmark suite
- [docs/usage.md](docs/usage.md) — CLI, API, and configuration reference
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — corpus attribution and license boundaries
