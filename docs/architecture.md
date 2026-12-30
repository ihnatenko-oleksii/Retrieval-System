# Architecture

## Project structure

```text
app/
  api/           # FastAPI endpoints (/retrieve, /ask, /ask/stream SSE, /ingest, /health)
  chunking/      # Recursive splitter + Contextual Retrieval (structural & cached LLM)
  core/          # Pydantic settings, RuntimeConfig, and shared data models
  embeddings/    # Model-aware embedding adapters (Qwen3, EmbeddingGemma 2, E5)
  evals/         # Retrieval evals, end-to-end RAG evals (Faithfulness/Citations/Abstention), BEIR runner
  generation/    # Unified LLMClient (Ollama/OpenRouter/Gemini/Groq), Generator, CitationVerifier & AbstentionGate
  ingestion/     # File loaders + incremental SHA-256 sync manifest pipeline
  mcp/           # Model Context Protocol (MCP) JSON-RPC 2.0 stdio server
  retrieval/     # Core hybrid retriever, fusion primitives, rerankers (CrossEncoder/Qwen3/FlashRank/ColBERT), Agentic CRAG
  ui/            # Gradio applications
  vector_store/  # Persistent ChromaDB + BM25 stores with chunk-level deletion
experiments/     # Isolated Phase 3-5 experimental retrieval extensions (PRF, LTR, Native BGE, MMR, routing)
notebooks/       # 1-click Google Colab T4 GPU benchmark suite (BEIR + Pareto + benchmark-v5)
docs/            # Documentation, frozen benchmark-v4, sealed benchmark-v5, and BEIR results
scripts/         # Reproducible evaluation and benchmark creation runners
main.py          # CLI entrypoint (ingest, ask, chat, evals, api, mcp, ui)
```

## 2026 Production Request Flow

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

## Core Design Principles

1. **Incremental SHA-256 Ingestion (`app/ingestion/pipeline.py`):** Tracks every file's SHA-256 digest and chunk IDs in a persistent manifest, skipping unchanged files, replacing modified files, and deleting removed files from both ChromaDB and BM25.
2. **Modular Core vs. Experiments (`app/retrieval/` vs. `experiments/`):** The validated production path (`Retriever._retrieve_core`) stays lean and fast. Historical Phase 3–5 experiments (query rewriting/expansion, PRF, adaptive routing, Native BGE-M3, LTR, MMR diversity) are isolated in `experiments/retrieval_pipeline.py` and only execute when explicitly enabled.
3. **Contextual Retrieval (`app/chunking/contextual.py`):** Supports zero-cost structural breadcrumbs (`[Document | Section]`) and optional Anthropic-style LLM situational prefixes cached per chunk via `LLMClient`.
4. **Unified LLM Client (`app/generation/llm_client.py`):** Keeps local Ollama as the zero-config default while supporting OpenRouter, Google AI Studio (Gemini API), Groq, and generic OpenAI-compatible APIs with exponential backoff on HTTP 429/5xx, atomic JSON disk response caching, and token streaming.
5. **Verified Grounded Generation (`app/generation/verifier.py`):** Combines pre-generation confidence-gated abstention with post-generation claim segmentation, `[n]` citation index validation, claim-to-chunk grounding checks, and optional unsupported-claim stripping.
6. **Bounded Agentic / Corrective RAG (`app/retrieval/agentic.py`):** Keeps simple queries single-shot, decomposes multi-hop queries into parallel sub-queries, grades evidence sufficiency, and caps corrective re-retrievals at 1–2 rounds with full per-stage latency telemetry.
7. **Interfaces:** Exposed via Typer CLI (`main.py`), FastAPI (`/retrieve`, `/ask`, `/ask/stream` SSE, `/ingest`, `/health`), Gradio UIs, and a standards-compliant MCP stdio server (`main.py mcp`).
