from __future__ import annotations

from typing import Protocol

import httpx

from .contracts import DocumentHit, MLDecision


class MLClient(Protocol):
    def get_segment_decision(self, segment_id: str) -> MLDecision: ...


class RAGClient(Protocol):
    def search(self, query: str, top_k: int = 3) -> list[DocumentHit]: ...


class HttpMLClient:
    """Calls ml-intelligence-platform GET /v1/segments/{segment_id}/decision."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get_segment_decision(self, segment_id: str) -> MLDecision:
        r = httpx.get(f"{self.base_url}/v1/segments/{segment_id}/decision", timeout=self.timeout)
        r.raise_for_status()
        return MLDecision.model_validate(r.json())


class HttpRAGClient:
    """Calls cpu-hybrid-rag POST /query and normalizes hits to DocumentHit."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def search(self, query: str, top_k: int = 3) -> list[DocumentHit]:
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
