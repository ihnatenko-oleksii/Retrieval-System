"""Model Context Protocol (MCP) stdio server exposing Retrieval-System tools."""

from app.mcp.server import MCPServer, run_stdio_server

__all__ = ["MCPServer", "run_stdio_server"]
