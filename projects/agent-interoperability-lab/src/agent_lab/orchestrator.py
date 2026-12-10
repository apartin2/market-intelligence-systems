from __future__ import annotations

import uuid
from datetime import datetime

from .clients import MLClient, RAGClient
from .contracts import AgentRecommendation, DocumentHit, MLDecision
from .guardrails import check_freshness
from .synthesizer import Narrator, grounded_narrative


class IntelligenceOrchestrator:
    """Direct-mode planner composing ML decisions + RAG evidence with deterministic guardrails."""

    def __init__(
        self,
        ml_client: MLClient,
        rag_client: RAGClient,
        narrator: Narrator | None = None,
        max_age_days: int = 30,
    ) -> None:
        self.ml = ml_client
        self.rag = rag_client
        self.narrator = narrator
        self.max_age_days = max_age_days

    def ask(
        self, query: str, segment_id: str, top_k: int = 3, now: datetime | None = None
    ) -> AgentRecommendation:
        assumptions: list[str] = []
        decision: MLDecision | None = None
        docs: list[DocumentHit] = []

        try:
            decision = self.ml.get_segment_decision(segment_id)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully with explicit assumptions
            assumptions.append(f"ML_UNAVAILABLE: {type(exc).__name__}")

        try:
            docs = self.rag.search(query, top_k=top_k)
        except Exception as exc:  # noqa: BLE001
            assumptions.append(f"RAG_UNAVAILABLE: {type(exc).__name__}")

        if not docs:
            assumptions.append("NO_DOCUMENT_EVIDENCE: answer relies solely on model outputs if present.")

        stale = False
        if decision is not None:
            fresh, age = check_freshness(decision.as_of, now=now, max_age_days=self.max_age_days)
            if not fresh:
                stale = True
                assumptions.append(f"STALE_MODEL_ARTIFACT: as_of is {age} days old (> {self.max_age_days}d).")

        narrative, verified, rejected_nums = grounded_narrative(query, decision, docs, self.narrator)
        if rejected_nums:
            assumptions.append(f"NARRATOR_FALLBACK: rejected ungrounded numbers {rejected_nums}.")

        if decision is None and not docs:
            confidence = "insufficient_evidence"
        elif decision is None or not docs or stale:
            confidence = "qualified"
        else:
            confidence = "high"

        return AgentRecommendation(
            recommendation=narrative,
            confidence=confidence,
            model_evidence=decision.model_dump() if decision else {},
            document_evidence=[d.model_dump() for d in docs],
            assumptions=assumptions,
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            grounding_verified=verified,
        )
