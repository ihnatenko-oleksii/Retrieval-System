"""Unit tests for the Phase 5 MCP stdio JSON-RPC 2.0 server."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock

from app.mcp.server import MCPServer, run_stdio_server
from app.vector_store.bm25_store import BM25Store
from tests.conftest import make_chunk, make_meta


class TestMCPServerProtocol:
    def test_initialize_ping_and_tools_list(self):
        server = MCPServer(vector_store=MagicMock(), bm25_store=MagicMock(), retriever=MagicMock())

        init = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init["result"]["serverInfo"]["name"] == "retrieval-system-mcp"
        assert "tools" in init["result"]["capabilities"]

        assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        ping = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert ping["result"] == {}

        tools = server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tool_names = [t["name"] for t in tools["result"]["tools"]]
        assert tool_names == ["search_knowledge_base", "get_passage", "ingest_directory"]

    def test_search_knowledge_base_returns_grounded_citations(self):
        retriever = MagicMock()
        retriever.retrieve.return_value = [
            ("asyncio.gather runs awaitables concurrently.", make_meta("asyncio.md", 0, file_name="asyncio.md"), 0.91)
        ]
        retriever.last_trace = {"query_variant_count": 1}
        server = MCPServer(vector_store=MagicMock(), bm25_store=MagicMock(), retriever=retriever)

        resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "search_knowledge_base", "arguments": {"query": "asyncio.gather", "top_k": 3}},
            }
        )
        assert resp["result"]["isError"] is False
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert len(payload["passages"]) == 1
        assert payload["passages"][0]["citation_id"] == "[1]"
        assert payload["passages"][0]["file_name"] == "asyncio.md"

    def test_get_passage_and_ingest_directory_tools(self, tmp_path):
        bm25 = BM25Store(persist_dir=str(tmp_path / "storage"))
        bm25.add_chunks([make_chunk("WAL mode improves concurrency.", file_path="sqlite3.md", file_name="sqlite3.md", chunk_index=2)])
        vstore = MagicMock()
        server = MCPServer(vector_store=vstore, bm25_store=bm25, retriever=MagicMock())

        found = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "get_passage", "arguments": {"file_name": "sqlite3.md", "chunk_index": 2}},
            }
        )
        payload = json.loads(found["result"]["content"][0]["text"])
        assert payload["found"] is True
        assert "WAL mode" in payload["content"]

        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "note.md").write_text("Incremental MCP ingestion test.", encoding="utf-8")
        ingested = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "ingest_directory", "arguments": {"directory": str(docs_dir)}},
            }
        )
        ing_payload = json.loads(ingested["result"]["content"][0]["text"])
        assert ing_payload["status"] == "success"
        assert ing_payload["sync_report"]["files_added"] == 1

    def test_stdio_loop_handles_requests_and_parse_errors(self):
        server = MCPServer(vector_store=MagicMock(), bm25_store=MagicMock(), retriever=MagicMock())
        stdin = io.StringIO('{"jsonrpc":"2.0","id":1,"method":"ping"}\nnot-json\n')
        stdout = io.StringIO()
        run_stdio_server(server, stdin=stdin, stdout=stdout)
        lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        assert lines[0]["id"] == 1
        assert lines[0]["result"] == {}
        assert lines[1]["error"]["code"] == -32700
