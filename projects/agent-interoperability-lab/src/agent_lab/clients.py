"""Typed HTTP clients for the ML decision service and the hybrid RAG service.

Both clients implement narrow Protocols (`MLClient`, `RAGClient`) so the orchestrator,
offline evals, and unit tests can swap in local mocks or future MCP/A2A transports
without touching business logic.
"""

from __future__ import annotations

from typing import Protocol

import httpx

from .contracts import DocumentHit, MLDecision


class MLClient(Protocol):
    """Contract for retrieving segment-level propensity decisions."""

    def get_segment_decision(self, segment_id: str) -> MLDecision: ...


class RAGClient(Protocol):
    """Contract for retrieving cited document evidence."""

    def search(self, query: str, top_k: int = 3) -> list[DocumentHit]: ...


class HttpMLClient:
    """HTTP adapter for `ml-intelligence-platform` (`GET /v1/segments/{segment_id}/decision`)."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get_segment_decision(self, segment_id: str) -> MLDecision:
        r = httpx.get(f"{self.base_url}/v1/segments/{segment_id}/decision", timeout=self.timeout)
        r.raise_for_status()
        return MLDecision.model_validate(r.json())


class HttpRAGClient:
    """HTTP adapter for `cpu-hybrid-rag` (`POST /query`), normalizing hits to `DocumentHit`."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def search(self, query: str, top_k: int = 3) -> list[DocumentHit]:
        # Request retrieval-only (`answer: False`) so all prose synthesis passes through
        # our own numeric-grounding and citation-coverage gates.
        r = httpx.post(
            f"{self.base_url}/query",
            headers={"x-api-key": self.api_key},
            json={"query": query, "top_k": top_k, "answer": False},
            timeout=self.timeout,
        )
        r.raise_for_status()
        hits = r.json().get("hits", [])
        return [
            DocumentHit(
                document_id=h["chunk_id"],
                title=h["filename"],
                excerpt=h["text"],
                score=float(h["score"]),
                page=h.get("page"),
                source=h.get("source", "text"),
            )
            for h in hits
        ]
