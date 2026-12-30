# Sealed `benchmark-v5` Results (`test` split)

- **Queries:** 36 (natural-language: single-hop, multi-hop, unanswerable)
- **LLM Model:** `liquid/lfm-3-1.7b:free` (`openrouter`)

## Retrieval Performance (Answerable Queries)

| System | Recall@5 (95% CI) | Single-Hop R@5 | Multi-Hop R@5 | MRR@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| bm25-single-shot | 0.885 [0.808, 0.962] | 1.000 | 0.750 | 0.974 | 11.0 | 20.7 |
| contextual-bm25-grounded | 0.865 [0.788, 0.942] | 1.000 | 0.708 | 0.974 | 12.2 | 20.1 |
| contextual-agentic-crag | 0.942 [0.865, 1.000] | 1.000 | 0.875 | 0.974 | 14.8 | 35.3 |

## End-to-End Grounded Generation & Abstention

| System | Faithfulness | Citation F1 | Abstention Acc (95% CI) | Abstention F1 | Answerable Coverage | Invalid Cit. Rate |
|---|---:|---:|---:|---:|---:|---:|
| bm25-single-shot | 0.882 | 0.587 | 0.861 [0.750, 0.972] | 0.800 | 0.808 | 0.000 |
| contextual-bm25-grounded | 0.899 | 0.625 | 0.722 [0.556, 0.861] | 0.545 | 0.769 | 0.050 |
| contextual-agentic-crag | 0.890 | 0.623 | 0.917 [0.806, 1.000] | 0.870 | 0.885 | 0.000 |

## Paired Bootstrap 95% CIs vs. `bm25-single-shot`

| Candidate | Metric | Observed Delta | 95% CI | Crosses Zero |
|---|---|---:|---:|---:|
| contextual-bm25-grounded | recall_at_5 | -0.0192 | [-0.0577, +0.0000] | True |
| contextual-bm25-grounded | mrr_at_5 | +0.0000 | [+0.0000, +0.0000] | True |
| contextual-bm25-grounded | abstention_accuracy | -0.1389 | [-0.2778, -0.0278] | False |
| contextual-agentic-crag | recall_at_5 | +0.0577 | [-0.0192, +0.1346] | True |
| contextual-agentic-crag | mrr_at_5 | +0.0000 | [+0.0000, +0.0000] | True |
| contextual-agentic-crag | abstention_accuracy | +0.0556 | [-0.0556, +0.1667] | True |

## Honest Failure Modes Observed

### `bm25-single-shot`
- `v5-test-sh-01` (false_abstention): How does asyncio.gather handle exceptions when return_exceptions is set to True?
- `v5-test-sh-11` (false_abstention): How does tempfile.NamedTemporaryFile behave with delete=True across platforms?
- `v5-test-mh-02` (retrieval_miss_multi_hop): How do threading worker pools and queue.Queue work together for producer-consumer task processing?
- `v5-test-mh-06` (retrieval_miss_multi_hop): Compare io.StringIO in-memory text streams versus pathlib.Path.open for disk file I/O.

### `contextual-bm25-grounded`
- `v5-test-sh-01` (false_abstention): How does asyncio.gather handle exceptions when return_exceptions is set to True?
- `v5-test-sh-11` (false_abstention): How does tempfile.NamedTemporaryFile behave with delete=True across platforms?
- `v5-test-mh-02` (retrieval_miss_multi_hop): How do threading worker pools and queue.Queue work together for producer-consumer task processing?
- `v5-test-mh-06` (retrieval_miss_multi_hop): Compare io.StringIO in-memory text streams versus pathlib.Path.open for disk file I/O.

### `contextual-agentic-crag`
- `v5-test-sh-01` (false_abstention): How does asyncio.gather handle exceptions when return_exceptions is set to True?
- `v5-test-sh-11` (false_abstention): How does tempfile.NamedTemporaryFile behave with delete=True across platforms?
- `v5-test-mh-02` (retrieval_miss_multi_hop): How do threading worker pools and queue.Queue work together for producer-consumer task processing?
- `v5-test-mh-07` (retrieval_miss_multi_hop): How do inspect.signature and typing.get_type_hints work together to introspect annotated functions?
