# Sealed `benchmark-v5` Results (`test` split)

- **Queries:** 36 (natural-language: single-hop, multi-hop, unanswerable)
- **LLM Model:** `google/gemini-3.5-flash-lite` (`openrouter`)

## Retrieval Performance (Answerable Queries)

| System | Recall@5 (95% CI) | Single-Hop R@5 | Multi-Hop R@5 | MRR@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| bm25-single-shot | 0.885 [0.808, 0.962] | 1.000 | 0.750 | 0.974 | 14.1 | 24.8 |
| contextual-bm25-grounded | 0.865 [0.788, 0.942] | 1.000 | 0.708 | 0.974 | 18.6 | 30.0 |
| contextual-agentic-crag | 0.942 [0.865, 1.000] | 1.000 | 0.875 | 0.974 | 20.0 | 46.7 |

## End-to-End Grounded Generation & Abstention

| System | Faithfulness | Citation F1 | Abstention Acc (95% CI) | Abstention F1 | Answerable Coverage | Invalid Cit. Rate |
|---|---:|---:|---:|---:|---:|---:|
| bm25-single-shot | 0.958 | 0.902 | 0.750 [0.611, 0.889] | 0.690 | 0.654 | 0.000 |
| contextual-bm25-grounded | 0.984 | 0.944 | 0.722 [0.583, 0.861] | 0.667 | 0.615 | 0.000 |
| contextual-agentic-crag | 0.968 | 0.913 | 0.778 [0.639, 0.917] | 0.714 | 0.692 | 0.000 |

## Paired Bootstrap 95% CIs vs. `bm25-single-shot`

| Candidate | Metric | Observed Delta | 95% CI | Crosses Zero |
|---|---|---:|---:|---:|
| contextual-bm25-grounded | recall_at_5 | -0.0192 | [-0.0577, +0.0000] | True |
| contextual-bm25-grounded | mrr_at_5 | +0.0000 | [+0.0000, +0.0000] | True |
| contextual-bm25-grounded | abstention_accuracy | -0.0278 | [-0.0833, +0.0000] | True |
| contextual-agentic-crag | recall_at_5 | +0.0577 | [-0.0192, +0.1346] | True |
| contextual-agentic-crag | mrr_at_5 | +0.0000 | [+0.0000, +0.0000] | True |
| contextual-agentic-crag | abstention_accuracy | +0.0278 | [-0.0556, +0.1389] | True |

## Honest Failure Modes Observed

### `bm25-single-shot`
- `v5-test-sh-01` (false_abstention): How does asyncio.gather handle exceptions when return_exceptions is set to True?
- `v5-test-sh-06` (false_abstention): How does json.dumps handle custom object serialization via the default argument?
- `v5-test-sh-11` (false_abstention): How does tempfile.NamedTemporaryFile behave with delete=True across platforms?
- `v5-test-sh-12` (false_abstention): When should time.monotonic or time.perf_counter be used instead of time.time?

### `contextual-bm25-grounded`
- `v5-test-sh-01` (false_abstention): How does asyncio.gather handle exceptions when return_exceptions is set to True?
- `v5-test-sh-06` (false_abstention): How does json.dumps handle custom object serialization via the default argument?
- `v5-test-sh-11` (false_abstention): How does tempfile.NamedTemporaryFile behave with delete=True across platforms?
- `v5-test-sh-12` (false_abstention): When should time.monotonic or time.perf_counter be used instead of time.time?

### `contextual-agentic-crag`
- `v5-test-sh-01` (false_abstention): How does asyncio.gather handle exceptions when return_exceptions is set to True?
- `v5-test-sh-06` (false_abstention): How does json.dumps handle custom object serialization via the default argument?
- `v5-test-sh-11` (false_abstention): How does tempfile.NamedTemporaryFile behave with delete=True across platforms?
- `v5-test-sh-12` (false_abstention): When should time.monotonic or time.perf_counter be used instead of time.time?
