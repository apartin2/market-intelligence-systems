"""LangChain StructuredTool adapters implementing MLClient and RAGClient.

Each adapter wraps the underlying deterministic client in a LangChain `StructuredTool`
with an explicit Pydantic `args_schema`, then validates the returned payload back into
the shared `MLDecision` or `DocumentHit` contract.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..clients import MLClient, RAGClient
from ..contracts import DocumentHit, MLDecision


class SegmentDecisionInput(BaseModel):
    """Validated input schema for the ML segment decision LangChain tool."""

    segment_id: str = Field(..., min_length=1, max_length=128)


class RAGSearchInput(BaseModel):
    """Validated input schema for the hybrid RAG search LangChain tool."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=20)


class LangChainMLClient:
    """Adapter exposing an `MLClient` through a LangChain `StructuredTool`."""

    def __init__(self, inner: MLClient) -> None:
        self._inner = inner

        def _run(segment_id: str) -> dict[str, Any]:
            return self._inner.get_segment_decision(segment_id).model_dump()

        self.tool: StructuredTool = StructuredTool.from_function(
            func=_run,
            name="get_segment_decision",
            description="Fetch a calibrated segment-level repeat-purchase propensity decision.",
            args_schema=SegmentDecisionInput,
        )

    def get_segment_decision(self, segment_id: str) -> MLDecision:
        payload = self.tool.invoke({"segment_id": segment_id})
        return MLDecision.model_validate(payload)


class LangChainRAGClient:
    """Adapter exposing a `RAGClient` through a LangChain `StructuredTool`."""

    def __init__(self, inner: RAGClient) -> None:
        self._inner = inner

        def _run(query: str, top_k: int = 3) -> list[dict[str, Any]]:
            return [hit.model_dump() for hit in self._inner.search(query=query, top_k=top_k)]

        self.tool: StructuredTool = StructuredTool.from_function(
            func=_run,
            name="search_knowledge_base",
            description="Search policy and playbook documents using hybrid retrieval.",
            args_schema=RAGSearchInput,
        )

    def search(self, query: str, top_k: int = 3) -> list[DocumentHit]:
        payload = self.tool.invoke({"query": query, "top_k": top_k})
        return [DocumentHit.model_validate(item) for item in payload]
