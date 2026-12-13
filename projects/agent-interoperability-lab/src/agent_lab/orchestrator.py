"""Intelligence orchestrator composing routed ML + RAG calls with telemetry and inline evals."""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from .clients import MLClient, RAGClient
from .contracts import (
    AgentRecommendation,
    DocumentHit,
    InlineEvalResult,
    MLDecision,
    StageSpan,
)
from .guardrails import check_freshness, verify_citation_coverage, verify_numeric_grounding
from .router import IntentRouter, Router
from .synthesizer import Narrator, grounded_narrative


class IntelligenceOrchestrator:
    """Direct-mode planner: route -> fetch evidence -> freshness gate -> synthesize -> inline eval."""

    def __init__(
        self,
        ml_client: MLClient,
        rag_client: RAGClient,
        narrator: Narrator | None = None,
        router: Router | None = None,
        max_age_days: int = 30,
    ) -> None:
        self.ml = ml_client
        self.rag = rag_client
        self.narrator = narrator
        self.router = router or IntentRouter()
        self.max_age_days = max_age_days

    def ask(
        self, query: str, segment_id: str, top_k: int = 3, now: datetime | None = None
    ) -> AgentRecommendation:
        spans: list[StageSpan] = []
        assumptions: list[str] = []
        decision: MLDecision | None = None
        docs: list[DocumentHit] = []

        # 1. Route the query and resolve any segment mentioned in natural language.
        t0 = time.perf_counter()
        route_decision = self.router.route(query, default_segment_id=segment_id)
        route = route_decision.route
        target_segment = route_decision.segment_id
        spans.append(
            StageSpan(
                stage="route",
                status="ok",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                detail=f"{route} ({route_decision.method}, p={route_decision.confidence:.2f}, seg={target_segment})",
            )
        )

        # 2. Fetch quantitative ML decision and qualitative RAG evidence (in parallel when combined).
        def _fetch_ml() -> tuple[MLDecision | None, StageSpan, str | None]:
            t_ml = time.perf_counter()
            try:
                dec = self.ml.get_segment_decision(target_segment)
                return dec, StageSpan(stage="ml_fetch", status="ok", latency_ms=round((time.perf_counter() - t_ml) * 1000, 3)), None
            except Exception as exc:  # noqa: BLE001 - degrade gracefully with explicit assumptions
                return (
                    None,
                    StageSpan(stage="ml_fetch", status="error", latency_ms=round((time.perf_counter() - t_ml) * 1000, 3), detail=type(exc).__name__),
                    f"ML_UNAVAILABLE: {type(exc).__name__}",
                )

        def _fetch_rag() -> tuple[list[DocumentHit], StageSpan, list[str]]:
            t_rag = time.perf_counter()
            notes: list[str] = []
            try:
                hits = self.rag.search(query, top_k=top_k)
                span = StageSpan(stage="rag_fetch", status="ok", latency_ms=round((time.perf_counter() - t_rag) * 1000, 3), detail=f"hits={len(hits)}")
            except Exception as exc:  # noqa: BLE001
                hits = []
                span = StageSpan(stage="rag_fetch", status="error", latency_ms=round((time.perf_counter() - t_rag) * 1000, 3), detail=type(exc).__name__)
                notes.append(f"RAG_UNAVAILABLE: {type(exc).__name__}")
            if not hits:
                notes.append("NO_DOCUMENT_EVIDENCE: answer relies solely on model outputs if present.")
            return hits, span, notes

        if route == "combined":
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_ml = pool.submit(_fetch_ml)
                f_rag = pool.submit(_fetch_rag)
                decision, ml_span, ml_note = f_ml.result()
                docs, rag_span, rag_notes = f_rag.result()
            spans.extend([ml_span, rag_span])
            if ml_note:
                assumptions.append(ml_note)
            assumptions.extend(rag_notes)
        elif route == "ml_only":
            decision, ml_span, ml_note = _fetch_ml()
            spans.append(ml_span)
            if ml_note:
                assumptions.append(ml_note)
            spans.append(StageSpan(stage="rag_fetch", status="skipped", latency_ms=0.0, detail=f"route={route}"))
        else:
            spans.append(StageSpan(stage="ml_fetch", status="skipped", latency_ms=0.0, detail=f"route={route}"))
            docs, rag_span, rag_notes = _fetch_rag()
            spans.append(rag_span)
            assumptions.extend(rag_notes)

        # 4. Enforce model freshness (`as_of`) so stale predictions cannot be presented as high confidence.
        t0 = time.perf_counter()
        freshness_ok = True
        stale = False
        if decision is not None:
            freshness_ok, age = check_freshness(decision.as_of, now=now, max_age_days=self.max_age_days)
            if not freshness_ok:
                stale = True
                assumptions.append(f"STALE_MODEL_ARTIFACT: as_of is {age} days old (> {self.max_age_days}d).")
            spans.append(
                StageSpan(
                    stage="freshness_gate",
                    status="ok",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                    detail=f"age_days={age}",
                )
            )
        else:
            spans.append(StageSpan(stage="freshness_gate", status="skipped", latency_ms=0.0))

        # 5. Synthesize prose (deterministic template by default, or guarded LLM narrator).
        t0 = time.perf_counter()
        narrative, verified, rejected_nums, rejected_cites = grounded_narrative(query, decision, docs, self.narrator)
        if rejected_nums:
            assumptions.append(f"NARRATOR_FALLBACK_NUMBERS: rejected ungrounded numbers {rejected_nums}.")
        if rejected_cites:
            assumptions.append(f"NARRATOR_FALLBACK_CITATIONS: rejected invalid citations {rejected_cites}.")
        spans.append(StageSpan(stage="synthesis", status="ok", latency_ms=round((time.perf_counter() - t0) * 1000, 3)))

        # 6. Run final inline evals on the exact string returned to the caller.
        t0 = time.perf_counter()
        num_ok, bad_nums = verify_numeric_grounding(narrative, decision, docs)
        cite_ok, bad_cites = verify_citation_coverage(narrative, docs)
        inline_eval = InlineEvalResult(
            freshness_ok=freshness_ok,
            numeric_grounding_ok=num_ok,
            citation_coverage_ok=cite_ok,
            ungrounded_numbers=bad_nums,
            invalid_citations=bad_cites,
        )
        spans.append(StageSpan(stage="inline_eval", status="ok", latency_ms=round((time.perf_counter() - t0) * 1000, 3)))

        # Confidence reflects evidence completeness for the chosen route + model freshness.
        if decision is None and not docs:
            confidence = "insufficient_evidence"
        elif (route == "combined" and (decision is None or not docs)) or stale:
            confidence = "qualified"
        else:
            confidence = "high"

        return AgentRecommendation(
            route=route,
            route_decision=route_decision,
            recommendation=narrative,
            confidence=confidence,
            model_evidence=decision.model_dump() if decision else {},
            document_evidence=[d.model_dump() for d in docs],
            assumptions=assumptions,
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            grounding_verified=verified and num_ok and cite_ok,
            inline_eval=inline_eval,
            telemetry=spans,
        )
