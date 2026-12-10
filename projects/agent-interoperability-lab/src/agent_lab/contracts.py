from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RouteKind = Literal["ml_only", "rag_only", "combined"]


class MLDecision(BaseModel):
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
    document_id: str
    title: str
    excerpt: str
    citation_url: str | None = None
    score: float
    page: int | None = None
    source: str = "text"


class StageSpan(BaseModel):
    stage: str
    status: Literal["ok", "error", "skipped"]
    latency_ms: float
    detail: str | None = None


class InlineEvalResult(BaseModel):
    freshness_ok: bool
    numeric_grounding_ok: bool
    citation_coverage_ok: bool
    ungrounded_numbers: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    segment_id: str = Field(default="high_value", min_length=1, max_length=128)
    top_k: int = Field(default=3, ge=1, le=20)


class AgentRecommendation(BaseModel):
    route: RouteKind
    recommendation: str
    confidence: Literal["high", "qualified", "low", "insufficient_evidence"]
    model_evidence: dict[str, Any]
    document_evidence: list[dict[str, Any]]
    assumptions: list[str]
    run_id: str
    grounding_verified: bool
    inline_eval: InlineEvalResult
    telemetry: list[StageSpan]
