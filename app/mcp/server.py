"""Standards-compliant MCP JSON-RPC 2.0 stdio server for Retrieval-System.

Exposes three tools for AI coding assistants and agents:
- `search_knowledge_base`: Hybrid (or bounded Agentic CRAG) search returning grounded passages & citations.
- `get_passage`: Retrieve a specific indexed passage by `file_name` and `chunk_index`.
- `ingest_directory`: Incrementally sync a directory using SHA-256 change detection.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any, TextIO

from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.agentic import AgenticCRAGRetriever
from app.retrieval.retriever import Retriever
from app.vector_store.bm25_store import BM25Store
from app.vector_store.chroma_store import VectorStore

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "retrieval-system-mcp", "version": "1.0.0"}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_knowledge_base",
        "description": (
            "Search the indexed knowledge base using Qwen3 + BM25 hybrid retrieval "
            "(or bounded Agentic CRAG for multi-hop queries) and return grounded passages with citations."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language or keyword search query."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                "agentic": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enable bounded Agentic CRAG decomposition & corrective retrieval.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_passage",
        "description": "Fetch a specific indexed passage and metadata by relative file_name and chunk_index.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_name": {"type": "string", "description": "Relative source file name (e.g., 'asyncio.md')."},
                "chunk_index": {"type": "integer", "minimum": 0, "description": "Zero-based chunk index."},
            },
            "required": ["file_name", "chunk_index"],
        },
    },
    {
        "name": "ingest_directory",
        "description": "Incrementally ingest or sync a directory into ChromaDB and BM25 using SHA-256 hashing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Path to a directory of documents to ingest."},
                "full_rebuild": {
                    "type": "boolean",
                    "default": False,
                    "description": "Force full re-ingestion ignoring SHA-256 manifest.",
                },
            },
            "required": ["directory"],
        },
    },
]


class MCPServer:
    """Stateless JSON-RPC 2.0 handler implementing the MCP tool server protocol."""

    def __init__(
        self,
        *,
        vector_store: Any | None = None,
        bm25_store: Any | None = None,
        retriever: Any | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._bm25_store = bm25_store
        self._retriever = retriever

    def _get_stores(self) -> tuple[Any, Any]:
        if self._vector_store is None:
            self._vector_store = VectorStore()
        if self._bm25_store is None:
            self._bm25_store = BM25Store()
        return self._vector_store, self._bm25_store

    def _get_retriever(self) -> Any:
        if self._retriever is None:
            vstore, bm25 = self._get_stores()
            self._retriever = Retriever(vstore, bm25)
        return self._retriever

    def _tool_search_knowledge_base(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query must be a non-empty string")
        top_k = max(1, min(int(args.get("top_k", 5)), 20))
        use_agentic = bool(args.get("agentic", False))

        retriever = self._get_retriever()
        t0 = time.perf_counter()
        abstain = False
        trace: dict[str, Any] = {}
        if use_agentic:
            agentic_res = AgenticCRAGRetriever(retriever).retrieve(query, top_k=top_k)
            chunks = agentic_res.results
            abstain = agentic_res.abstain
            trace = agentic_res.to_trace_dict()
        else:
            chunks = retriever.retrieve(query, top_k=top_k)
            trace = dict(getattr(retriever, "last_trace", {}) or {})
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        passages = []
        for idx, (content, meta, score) in enumerate(chunks, start=1):
            passages.append(
                {
                    "citation_id": f"[{idx}]",
                    "source_id": idx,
                    "file_name": meta.get("file_name", "Unknown Source"),
                    "chunk_index": meta.get("chunk_index"),
                    "heading_path": meta.get("heading_path", ""),
                    "score": round(float(score), 4),
                    "content": content,
                }
            )

        return {
            "query": query,
            "abstain": abstain,
            "latency_ms": latency_ms,
            "passages": passages,
            "trace": trace,
        }

    def _tool_get_passage(self, args: dict[str, Any]) -> dict[str, Any]:
        file_name = str(args.get("file_name", "")).strip()
        chunk_index = int(args.get("chunk_index", -1))
        if not file_name or chunk_index < 0:
            raise ValueError("file_name (non-empty) and chunk_index (>= 0) are required")

        _, bm25 = self._get_stores()
        target_norm = file_name.replace("\\", "/").casefold()
        for record in getattr(bm25, "chunks", []):
            meta = record.get("metadata") or {}
            rec_name = str(meta.get("file_name", "")).replace("\\", "/").casefold()
            if rec_name == target_norm and meta.get("chunk_index") == chunk_index:
                return {
                    "found": True,
                    "id": record.get("id"),
                    "file_name": meta.get("file_name"),
                    "chunk_index": chunk_index,
                    "content": record.get("content", ""),
                    "metadata": meta,
                }
        return {"found": False, "file_name": file_name, "chunk_index": chunk_index}

    def _tool_ingest_directory(self, args: dict[str, Any]) -> dict[str, Any]:
        directory = str(args.get("directory", "")).strip()
        full_rebuild = bool(args.get("full_rebuild", False))
        if not directory or not os.path.isdir(directory):
            raise ValueError(f"Directory not found: {directory}")

        vstore, bm25 = self._get_stores()
        pipeline = IngestionPipeline()
        persist_dir = getattr(bm25, "persist_dir", None)
        manifest_path = os.path.join(persist_dir, "ingestion_manifest.json") if isinstance(persist_dir, str) else None
        report = pipeline.sync_directory(
            directory,
            vstore,
            bm25,
            manifest_path=manifest_path,
            full_rebuild=full_rebuild,
        )
        return {"status": "success", "sync_report": report.to_dict()}

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "search_knowledge_base":
            return self._tool_search_knowledge_base(arguments)
        if name == "get_passage":
            return self._tool_get_passage(arguments)
        if name == "ingest_directory":
            return self._tool_ingest_directory(arguments)
        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
        req_id = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params") or {}

        # Notifications have no `id` and expect no reply.
        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                tool_name = str(params.get("name", ""))
                tool_args = params.get("arguments") or {}
                payload = self._dispatch_tool(tool_name, tool_args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            logger.exception("MCP error handling %s", method)
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }


def run_stdio_server(
    server: MCPServer | None = None,
    *,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> None:
    """Run line-delimited JSON-RPC 2.0 MCP server loop over stdio."""
    srv = server or MCPServer()
    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            stdout.write(json.dumps(err) + "\n")
            stdout.flush()
            continue

        response = srv.handle_request(message)
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()
