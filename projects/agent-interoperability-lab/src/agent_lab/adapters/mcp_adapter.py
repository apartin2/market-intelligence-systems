"""Model Context Protocol (MCP) server and client adapters for MLClient and RAGClient.

Uses the official `mcp` Python SDK (`FastMCP` + `create_connected_server_and_client_session`)
so tool calls traverse real MCP JSON-RPC serialization, schema validation, and session
framing over an in-process memory transport.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult

from ..clients import MLClient, RAGClient
from ..contracts import DocumentHit, MLDecision


def build_mcp_server(
    ml_client: MLClient,
    rag_client: RAGClient,
    name: str = "market-intelligence-mcp",
) -> FastMCP:
    """Create a FastMCP server exposing the ML decision and RAG search tools."""
    server = FastMCP(name=name, log_level="ERROR")

    @server.tool(
        name="get_segment_decision",
        description="Fetch a calibrated segment-level repeat-purchase propensity decision.",
    )
    def get_segment_decision(segment_id: str) -> dict[str, Any]:
        return ml_client.get_segment_decision(segment_id).model_dump()

    @server.tool(
        name="search_knowledge_base",
        description="Search policy and playbook documents using hybrid retrieval.",
    )
    def search_knowledge_base(query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return [hit.model_dump() for hit in rag_client.search(query=query, top_k=top_k)]

    return server


def _decode_tool_result(result: CallToolResult) -> Any:
    """Extract structured JSON payload from an MCP CallToolResult or raise on tool error."""
    if result.isError:
        message = "MCP tool execution failed"
        if result.content:
            first = result.content[0]
            text = getattr(first, "text", None)
            if text:
                message = text
        raise RuntimeError(message)

    if result.structuredContent is not None:
        sc = result.structuredContent
        if isinstance(sc, dict) and "result" in sc and len(sc) == 1:
            return sc["result"]
        return sc

    if not result.content:
        return None
    if len(result.content) == 1:
        text = getattr(result.content[0], "text", None)
        if text is None:
            return None
        return json.loads(text)

    items = []
    for item in result.content:
        text = getattr(item, "text", None)
        if text is not None:
            items.append(json.loads(text))
    return items


class MCPSessionRunner:
    """Thread-safe persistent MCP ClientSession backed by a dedicated event-loop thread."""

    def __init__(self, server: FastMCP) -> None:
        self._server = server
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._session: Any = None
        self._startup_error: BaseException | None = None

    def start(self) -> "MCPSessionRunner":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            raise RuntimeError("Failed to initialize MCP session") from self._startup_error
        return self

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._session_lifecycle())
        finally:
            loop.close()

    async def _session_lifecycle(self) -> None:
        self._stop_event = asyncio.Event()
        try:
            async with create_connected_server_and_client_session(self._server) as session:
                await session.initialize()
                self._session = session
                self._ready.set()
                await self._stop_event.wait()
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if self._loop is None or self._session is None:
            raise RuntimeError("MCPSessionRunner is not started")

        async def _call() -> Any:
            result = await self._session.call_tool(name, arguments=arguments)
            return _decode_tool_result(result)

        future = asyncio.run_coroutine_threadsafe(_call(), self._loop)
        return future.result(timeout=15.0)

    def list_tool_names(self) -> list[str]:
        if self._loop is None or self._session is None:
            raise RuntimeError("MCPSessionRunner is not started")

        async def _list() -> list[str]:
            resp = await self._session.list_tools()
            return [tool.name for tool in resp.tools]

        future = asyncio.run_coroutine_threadsafe(_list(), self._loop)
        return future.result(timeout=15.0)

    def close(self) -> None:
        if self._loop is not None and self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "MCPSessionRunner":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class MCPMLClient:
    """`MLClient` implementation routing calls through a live MCP ClientSession."""

    def __init__(self, runner: MCPSessionRunner) -> None:
        self._runner = runner

    def get_segment_decision(self, segment_id: str) -> MLDecision:
        payload = self._runner.call_tool("get_segment_decision", {"segment_id": segment_id})
        return MLDecision.model_validate(payload)


class MCPRAGClient:
    """`RAGClient` implementation routing calls through a live MCP ClientSession."""

    def __init__(self, runner: MCPSessionRunner) -> None:
        self._runner = runner

    def search(self, query: str, top_k: int = 3) -> list[DocumentHit]:
        payload = self._runner.call_tool("search_knowledge_base", {"query": query, "top_k": top_k})
        return [DocumentHit.model_validate(item) for item in payload]
