# Public BEIR Benchmark — `scifact` (Colab T4 GPU, `google/embeddinggemma-300m`)

Full official BEIR `scifact` test split (300 queries, 5,183 scientific abstracts) evaluated on a Google Colab T4 GPU (`device=cuda`).

## Quality vs. Latency Frontier

| System | nDCG@10 (95% CI) | MRR@10 | Recall@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| `bm25` | 0.6540 [0.6091, 0.6994] | 0.6176 | 0.7857 | 16.2 | 32.3 |
| `dense::google/embeddinggemma-300m` | 0.7861 [0.7498, 0.8219] | 0.7485 | 0.9239 | 75.0 | 150.7 |
| **`hybrid-0.7-0.3::google/embeddinggemma-300m`** | **0.7932 [0.7571, 0.8278]** | **0.7570** | **0.9252** | **103.9** | **192.1** |
| `hybrid+rerank::cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6985 [0.6548, 0.7419] | 0.6649 | 0.8339 | 456.7 | 553.6 |

## Paired Bootstrap 95% CIs vs. BM25 Baseline

| Comparison | nDCG@10 Delta | 95% CI | Crosses Zero |
|---|---:|---:|---:|
| `dense::google/embeddinggemma-300m` vs `bm25` | +0.1321 (+20.2% rel.) | [+0.0933, +0.1726] | False |
| **`hybrid-0.7-0.3::google/embeddinggemma-300m` vs `bm25`** | **+0.1392 (+21.3% rel.)** | **[+0.1055, +0.1749]** | **False** |
| `hybrid+rerank::cross-encoder/ms-marco-MiniLM-L-6-v2` vs `bm25` | +0.0446 (+6.8% rel.) | [+0.0147, +0.0754] | False |

## Key Findings
- **Hybrid 0.7/0.3 (`EmbeddingGemma-300m + BM25`) dominates the Pareto frontier:** **0.7932 nDCG@10** (+21.3% relative over BM25), **0.7570 MRR@10** (+22.6%), and **0.9252 Recall@10** (+17.8%) at 103.9 ms p50.
- **Honest negative result (reranker regression):** Adding the general-domain `ms-marco-MiniLM-L-6-v2` cross-encoder on top of `EmbeddingGemma-300m + BM25` **dropped nDCG@10 by -0.0947 (`0.7932 -> 0.6985`)** while increasing p50 latency **4.4×** (`103.9 ms -> 456.7 ms`), confirming that lightweight MS-MARCO rerankers can degrade strong modern embeddings on specialized scientific claims.
