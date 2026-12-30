#!/usr/bin/env python3
"""Create and seal benchmark-v5 with natural-language single-hop, multi-hop, and unanswerable queries.

Uses a strict module-disjoint dev/test split over the existing Python stdlib corpus
(`docs/benchmark_v4/corpus/python_stdlib`, read-only) with zero template duplication artifacts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "docs" / "benchmark_v4" / "corpus" / "python_stdlib"
OUT_DIR = ROOT / "docs" / "benchmark_v5"

# Disjoint DEV modules: argparse, array, contextlib, decimal, enum, functools, itertools,
# logging, pickle, re, shutil, signal, statistics, string, warnings, weakref
DEV_CASES = [
    # Single-hop (6)
    {
        "case_id": "v5-dev-sh-01",
        "query": "How do I create mutually exclusive command-line flags with argparse?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["argparse.md"],
    },
    {
        "case_id": "v5-dev-sh-02",
        "query": "How can contextlib.ExitStack manage a dynamic number of context managers?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["contextlib.md"],
    },
    {
        "case_id": "v5-dev-sh-03",
        "query": "What rounding modes and precision controls does the decimal module provide?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["decimal.md"],
    },
    {
        "case_id": "v5-dev-sh-04",
        "query": "How does functools.lru_cache memoize function calls and report cache hits?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["functools.md"],
    },
    {
        "case_id": "v5-dev-sh-05",
        "query": "Why is unpickling untrusted data with the pickle module a security risk?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["pickle.md"],
    },
    {
        "case_id": "v5-dev-sh-06",
        "query": "How do weakref.WeakValueDictionary entries behave when objects are garbage collected?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["weakref.md"],
    },
    # Multi-hop (5)
    {
        "case_id": "v5-dev-mh-01",
        "query": "Compare how logging handlers propagate records versus how warnings filters suppress or escalate alerts.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["logging.md", "warnings.md"],
    },
    {
        "case_id": "v5-dev-mh-02",
        "query": "How do itertools.groupby and functools.reduce differ when aggregating sequences?",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["itertools.md", "functools.md"],
    },
    {
        "case_id": "v5-dev-mh-03",
        "query": "Compare using re.sub for pattern replacement versus string.Template for safe user-facing substitution.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["re.md", "string.md"],
    },
    {
        "case_id": "v5-dev-mh-04",
        "query": "How do array.array typed buffers and statistics.fmean work together for numeric data?",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["array.md", "statistics.md"],
    },
    {
        "case_id": "v5-dev-mh-05",
        "query": "Compare shutil.copytree for recursive directory copies and signal.signal for handling SIGINT during long operations.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["shutil.md", "signal.md"],
    },
    # Unanswerable (4)
    {
        "case_id": "v5-dev-un-01",
        "query": "How do I configure a Kubernetes PodDisruptionBudget with minAvailable set to 2?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-dev-un-02",
        "query": "How does Redis Streams XREADGROUP acknowledge pending messages in a consumer group?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-dev-un-03",
        "query": "What is the Stripe-Signature header format for verifying Stripe webhook payloads?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-dev-un-04",
        "query": "How do you enable DynamoDB table locking for a Terraform S3 remote backend?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
]

# Disjoint SEALED TEST modules: asyncio, dataclasses, datetime, hashlib, heapq, http_client,
# http_server, importlib, inspect, io, json, multiprocessing, pathlib, platform, queue,
# secrets, selectors, socket, sqlite3, subprocess, sys, tempfile, threading, time,
# traceback, typing, unicodedata, urllib_parse, urllib_request, uuid, venv, zipfile
TEST_CASES = [
    # Single-hop (14)
    {
        "case_id": "v5-test-sh-01",
        "query": "How does asyncio.gather handle exceptions when return_exceptions is set to True?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["asyncio.md"],
    },
    {
        "case_id": "v5-test-sh-02",
        "query": "Why should mutable defaults in dataclasses use field(default_factory=...) instead of a literal list?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["dataclasses.md"],
    },
    {
        "case_id": "v5-test-sh-03",
        "query": "What is the difference between aware and naive objects in Python's datetime module?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["datetime.md"],
    },
    {
        "case_id": "v5-test-sh-04",
        "query": "How do you compute a SHA-256 digest incrementally with hashlib?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["hashlib.md"],
    },
    {
        "case_id": "v5-test-sh-05",
        "query": "How does heapq maintain the heap invariant when pushing and popping items?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["heapq.md"],
    },
    {
        "case_id": "v5-test-sh-06",
        "query": "How does json.dumps handle custom object serialization via the default argument?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["json.md"],
    },
    {
        "case_id": "v5-test-sh-07",
        "query": "How does pathlib.Path.glob differ from Path.rglob when matching files?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["pathlib.md"],
    },
    {
        "case_id": "v5-test-sh-08",
        "query": "Why should secrets.token_urlsafe be used instead of random for generating password reset tokens?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["secrets.md"],
    },
    {
        "case_id": "v5-test-sh-09",
        "query": "How do parameterized queries in sqlite3 prevent SQL injection attacks?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["sqlite3.md"],
    },
    {
        "case_id": "v5-test-sh-10",
        "query": "What happens when subprocess.run is called with check=True and the child exits non-zero?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["subprocess.md"],
    },
    {
        "case_id": "v5-test-sh-11",
        "query": "How does tempfile.NamedTemporaryFile behave with delete=True across platforms?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["tempfile.md"],
    },
    {
        "case_id": "v5-test-sh-12",
        "query": "When should time.monotonic or time.perf_counter be used instead of time.time?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["time.md"],
    },
    {
        "case_id": "v5-test-sh-13",
        "query": "What is the difference between uuid.uuid4 and uuid.uuid5?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["uuid.md"],
    },
    {
        "case_id": "v5-test-sh-14",
        "query": "How do you safely extract files from an archive using zipfile.ZipFile?",
        "query_type": "single_hop",
        "answerable": True,
        "expected_sources": ["zipfile.md"],
    },
    # Multi-hop (12)
    {
        "case_id": "v5-test-mh-01",
        "query": "Compare threading.Lock for synchronizing threads versus multiprocessing.Pool for CPU-bound parallelism.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["threading.md", "multiprocessing.md"],
    },
    {
        "case_id": "v5-test-mh-02",
        "query": "How do threading worker pools and queue.Queue work together for producer-consumer task processing?",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["threading.md", "queue.md"],
    },
    {
        "case_id": "v5-test-mh-03",
        "query": "Compare hashlib cryptographic hashing versus secrets.compare_digest for constant-time token verification.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["hashlib.md", "secrets.md"],
    },
    {
        "case_id": "v5-test-mh-04",
        "query": "Compare urllib.parse.urljoin for building URLs and http.client.HTTPSConnection for sending HTTP requests.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["urllib_parse.md", "http_client.md"],
    },
    {
        "case_id": "v5-test-mh-05",
        "query": "How do socket.settimeout and selectors.DefaultSelector differ when multiplexing non-blocking I/O?",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["socket.md", "selectors.md"],
    },
    {
        "case_id": "v5-test-mh-06",
        "query": "Compare io.StringIO in-memory text streams versus pathlib.Path.open for disk file I/O.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["io.md", "pathlib.md"],
    },
    {
        "case_id": "v5-test-mh-07",
        "query": "How do inspect.signature and typing.get_type_hints work together to introspect annotated functions?",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["inspect.md", "typing.md"],
    },
    {
        "case_id": "v5-test-mh-08",
        "query": "Compare importlib.import_module for dynamic imports versus sys.path for module search resolution.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["importlib.md", "sys.md"],
    },
    {
        "case_id": "v5-test-mh-09",
        "query": "How do traceback.format_exc and sys.exc_info expose exception stack frames?",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["traceback.md", "sys.md"],
    },
    {
        "case_id": "v5-test-mh-10",
        "query": "Compare http.server for local development serving versus urllib.request.urlopen for fetching remote URLs.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["http_server.md", "urllib_request.md"],
    },
    {
        "case_id": "v5-test-mh-11",
        "query": "Compare venv virtual environment isolation versus platform.python_version for inspecting runtime details.",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["venv.md", "platform.md"],
    },
    {
        "case_id": "v5-test-mh-12",
        "query": "How do unicodedata.normalize and json.dumps ensure_ascii affect non-ASCII text representation?",
        "query_type": "multi_hop",
        "answerable": True,
        "expected_sources": ["unicodedata.md", "json.md"],
    },
    # Unanswerable (10)
    {
        "case_id": "v5-test-un-01",
        "query": "How does PostgreSQL VACUUM FREEZE prevent transaction ID wraparound?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-test-un-02",
        "query": "How do I configure PyTorch FSDP2 fully_shard with mixed precision bfloat16?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-test-un-03",
        "query": "What is the syntax for Docker BuildKit RUN --mount=type=cache in a Dockerfile?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-test-un-04",
        "query": "How does Apache Kafka partition rebalancing work with CooperativeStickyAssignor?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-test-un-05",
        "query": "How do you write an Envoy proxy Lua filter to mutate upstream gRPC headers?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-test-un-06",
        "query": "What is the default garbage collection pause target for Go's GOGC and GOMEMLIMIT?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-test-un-07",
        "query": "How do Cloudflare Workers Durable Objects guarantee single-threaded consistency?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-test-un-08",
        "query": "How does Rust's Tokio work-stealing runtime schedule spawned async tasks across threads?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-test-un-09",
        "query": "How do I configure Prometheus Alertmanager inhibition rules to silence downstream alerts?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
    {
        "case_id": "v5-test-un-10",
        "query": "What is the ClickHouse ReplacingMergeTree deduplication behavior during background merges?",
        "query_type": "unanswerable",
        "answerable": False,
        "expected_sources": [],
    },
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_disjoint_splits() -> None:
    dev_sources = {src for c in DEV_CASES for src in c["expected_sources"]}
    test_sources = {src for c in TEST_CASES for src in c["expected_sources"]}
    overlap = dev_sources & test_sources
    if overlap:
        raise RuntimeError(f"Dev/test module leakage detected: {sorted(overlap)}")
    for src in dev_sources | test_sources:
        if not (CORPUS_DIR / src).exists():
            raise FileNotFoundError(f"Expected corpus file not found: {CORPUS_DIR / src}")


def main() -> None:
    _verify_disjoint_splits()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev_path = OUT_DIR / "dev.jsonl"
    test_path = OUT_DIR / "test.jsonl"
    dev_path.write_text("\n".join(json.dumps(c) for c in DEV_CASES) + "\n", encoding="utf-8")
    test_path.write_text("\n".join(json.dumps(c) for c in TEST_CASES) + "\n", encoding="utf-8")

    manifest = {
        "artifact": "benchmark-v5",
        "sealed_before_final_evaluation": True,
        "tuning_allowed_on_test": False,
        "corpus_reference": "docs/benchmark_v4/corpus/python_stdlib",
        "dev_count": len(DEV_CASES),
        "test_count": len(TEST_CASES),
        "dev_category_counts": {
            t: sum(1 for c in DEV_CASES if c["query_type"] == t) for t in ("single_hop", "multi_hop", "unanswerable")
        },
        "test_category_counts": {
            t: sum(1 for c in TEST_CASES if c["query_type"] == t) for t in ("single_hop", "multi_hop", "unanswerable")
        },
        "dev_sha256": _sha256_file(dev_path),
        "test_sha256": _sha256_file(test_path),
        "disjoint_modules_verified": True,
        "query_authoring": "natural-language engineering questions (single-hop, multi-hop, unanswerable); zero template artifacts",
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Created sealed benchmark-v5 in {OUT_DIR} ({len(DEV_CASES)} dev, {len(TEST_CASES)} test).")


if __name__ == "__main__":
    main()
