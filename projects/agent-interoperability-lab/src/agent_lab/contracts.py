"""Typed boundary contracts shared between the orchestrator, tools, and HTTP API.

All tool inputs/outputs and final agent responses are validated through Pydantic models so that:
1. Downstream consumers (UI, BFF, or A2A callers) receive a stable, versioned schema.
2. Any LLM component (router or narrator) is constrained to structured contracts rather than
   free-form tool execution.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RouteKind = Literal["ml_only", "rag_only", "combined"]


class RouteDecision(BaseModel):
    """Structured output of the query router, logged for auditability and routing evals."""

    route: RouteKind
    segment_id: str = Field(min_length=1, max_length=128)
    confidence: float = Field(ge=0.0, le=1.0)
    method: Literal["tfidf_nb", "llm_structured", "fallback"]
    rationale: str


class MLDecision(BaseModel):
    """Segment-level propensity decision returned by ml-intelligence-platform."""

    segment_id: str
    population: int
    mean_propensity: float
    top_decile_propensity: float
    recommendation: str
    priority: str
    reason_codes: list[str]
    model_version: str
    as_of: str


class DocumentHit(BaseModel):
    """Normalized retrieval hit returned by cpu-hybrid-rag."""

    document_id: str
    title: str
    excerpt: str
    citation_url: str | None = None
    score: float
    page: int | None = None
    source: str = "text"


class StageSpan(BaseModel):
    """Per-stage execution telemetry emitted for every request."""

    stage: str
    status: Literal["ok", "error", "skipped"]
    latency_ms: float
    detail: str | None = None


class InlineEvalResult(BaseModel):
    """Deterministic inline checks evaluated on the final response before returning to the user."""

    freshness_ok: bool
    numeric_grounding_ok: bool
    citation_coverage_ok: bool
    ungrounded_numbers: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    """Inbound user query. Optional unit-economics & comparison fields enable cross-signal arbitration."""

    query: str = Field(min_length=1, max_length=2000)
    segment_id: str = Field(default="high_value", min_length=1, max_length=128)
    compare_segment_id: str | None = Field(default=None, min_length=1, max_length=128)
    conversion_value: float | None = Field(default=None, gt=0)
    contact_cost: float | None = Field(default=None, ge=0)
    top_k: int = Field(default=3, ge=1, le=20)


class AgentRecommendation(BaseModel):
    """Final grounded intelligence response matching docs/contracts.md plus telemetry."""

    route: RouteKind
    route_decision: RouteDecision
    recommendation: str
    confidence: Literal["high", "qualified", "low", "insufficient_evidence"]
    model_evidence: dict[str, Any]
    comparison_evidence: dict[str, Any] = Field(default_factory=dict)
    decision_signals: dict[str, Any] = Field(default_factory=dict)
    document_evidence: list[dict[str, Any]]
    assumptions: list[str]
    run_id: str
    grounding_verified: bool
    inline_eval: InlineEvalResult
    telemetry: list[StageSpan]
