"""Tests for LangChain StructuredTool and MCP ClientSession interoperability adapters."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agent_lab.adapters import (
    LangChainMLClient,
    LangChainRAGClient,
    MCPMLClient,
    MCPRAGClient,
    MCPSessionRunner,
    build_mcp_server,
)
from agent_lab.eval import _MockML, _MockRAG
from agent_lab.orchestrator import IntelligenceOrchestrator
from agent_lab.router import IntentRouter

_NOW = datetime(2026, 12, 10, tzinfo=UTC)


def test_langchain_adapters_validate_inputs_and_preserve_contracts():
    ml_client = LangChainMLClient(_MockML("2026-12-01T00:00:00Z", fail=False))
    rag_client = LangChainRAGClient(_MockRAG(fail=False))

    decision = ml_client.get_segment_decision("high_value")
    hits = rag_client.search("outreach policy", top_k=2)

    assert decision.segment_id == "high_value"
    assert decision.mean_propensity == 0.73
    assert len(hits) == 1
    assert hits[0].document_id == "doc-1"

    with pytest.raises(ValidationError):
        ml_client.tool.invoke({"segment_id": ""})

    with pytest.raises(ValidationError):
        rag_client.tool.invoke({"query": "policy", "top_k": 99})


def test_mcp_adapters_discover_tools_and_preserve_fault_isolation():
    server = build_mcp_server(_MockML("2026-12-01T00:00:00Z", fail=False), _MockRAG(fail=False))
    with MCPSessionRunner(server) as runner:
        tools = runner.list_tool_names()
        assert "get_segment_decision" in tools
        assert "search_knowledge_base" in tools

        decision = MCPMLClient(runner).get_segment_decision("growth_accounts")
        hits = MCPRAGClient(runner).search("outreach policy", top_k=1)

        assert decision.segment_id == "growth_accounts"
        assert len(hits) == 1
        assert hits[0].document_id == "doc-1"

    # Fault isolation: tool failure inside MCP propagates so orchestrator degrades cleanly.
    failing_server = build_mcp_server(_MockML("2026-12-01T00:00:00Z", fail=True), _MockRAG(fail=False))
    with MCPSessionRunner(failing_server) as failing_runner:
        orch = IntelligenceOrchestrator(MCPMLClient(failing_runner), MCPRAGClient(failing_runner))
        res = orch.ask("Should we launch outreach for high_value given scores and policy rules?", "high_value", now=_NOW)
        assert res.confidence == "qualified"
        assert res.grounding_verified is True


def test_cross_mode_parity_on_combined_query():
    router = IntentRouter()
    query = "Should we launch outreach for growth accounts given scores and policy rules?"

    direct_orch = IntelligenceOrchestrator(
        _MockML("2026-12-01T00:00:00Z", fail=False),
        _MockRAG(fail=False),
        router=router,
    )
    lc_orch = IntelligenceOrchestrator(
        LangChainMLClient(_MockML("2026-12-01T00:00:00Z", fail=False)),
        LangChainRAGClient(_MockRAG(fail=False)),
        router=router,
    )

    server = build_mcp_server(_MockML("2026-12-01T00:00:00Z", fail=False), _MockRAG(fail=False))
    with MCPSessionRunner(server) as runner:
        mcp_orch = IntelligenceOrchestrator(
            MCPMLClient(runner),
            MCPRAGClient(runner),
            router=router,
        )

        r_direct = direct_orch.ask(query, "high_value", now=_NOW)
        r_lc = lc_orch.ask(query, "high_value", now=_NOW)
        r_mcp = mcp_orch.ask(query, "high_value", now=_NOW)

    for res in (r_lc, r_mcp):
        assert res.route == r_direct.route
        assert res.route_decision.segment_id == r_direct.route_decision.segment_id
        assert res.confidence == r_direct.confidence
        assert res.grounding_verified == r_direct.grounding_verified
        assert res.decision_signals == r_direct.decision_signals
