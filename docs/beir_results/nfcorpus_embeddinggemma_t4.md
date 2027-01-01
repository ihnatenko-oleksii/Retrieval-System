# Public BEIR Benchmark — `nfcorpus` (Colab T4 GPU, `google/embeddinggemma-300m`)

Full official BEIR `nfcorpus` test split (323 medical/nutrition queries, 3,633 documents) evaluated on a Google Colab T4 GPU (`device=cuda`, `batch_size=16`).

## Quality vs. Latency Frontier

| System | nDCG@10 (95% CI) | MRR@10 | Recall@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| `bm25` | 0.3052 [0.2711, 0.3400] | 0.5117 | 0.1449 | 2.6 | 8.0 |
| `dense::google/embeddinggemma-300m` | 0.3925 [0.3569, 0.4297] | 0.5952 | 0.1974 | 74.9 | 148.5 |
| **`hybrid-0.7-0.3::google/embeddinggemma-300m`** | **0.3977 [0.3613, 0.4347]** | **0.6115** | **0.1976** | **82.5** | **157.9** |

## Paired Bootstrap 95% CIs vs. BM25 Baseline

| Comparison | nDCG@10 Delta | 95% CI | Crosses Zero |
|---|---:|---:|---:|
| `dense::google/embeddinggemma-300m` vs `bm25` | +0.0873 (+28.6% rel.) | [+0.0635, +0.1112] | False |
| **`hybrid-0.7-0.3::google/embeddinggemma-300m` vs `bm25`** | **+0.0925 (+30.3% rel.)** | **[+0.0727, +0.1145]** | **False** |

## Key Findings
- **Hybrid 0.7/0.3 (`EmbeddingGemma-300m + BM25`) achieves +30.3% relative nDCG@10 (`0.3977` vs. `0.3052`)**, **+19.5% MRR@10 (`0.6115` vs. `0.5117`)**, and **+36.4% Recall@10 (`0.1976` vs. `0.1449`)** over BM25, and outperforms dense-only on all three metrics at `82.5 ms` p50.
