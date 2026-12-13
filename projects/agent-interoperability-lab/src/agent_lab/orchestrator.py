"""Intelligence orchestrator composing routed ML + RAG calls with telemetry and inline evals."""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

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


def _compute_decision_signals(
    decision: MLDecision | None,
    comparison: MLDecision | None,
    conversion_value: float | None,
    contact_cost: float | None,
) -> dict[str, Any]:
    """Derive deterministic business-arbitration signals (unit economics & segment deltas)."""
    signals: dict[str, Any] = {}
    if decision is not None and conversion_value is not None and contact_cost is not None:
        breakeven = contact_cost / conversion_value
        ev_per_contact = decision.mean_propensity * conversion_value - contact_cost
        signals.update(
            {
                "conversion_value": round(conversion_value, 2),
                "contact_cost": round(contact_cost, 2),
                "breakeven_prob": round(breakeven, 4),
                "mean_above_breakeven": decision.mean_propensity >= breakeven,
                "top_decile_above_breakeven": decision.top_decile_propensity >= breakeven,
                "expected_ev_per_contact": round(ev_per_contact, 2),
            }
        )
    if decision is not None and comparison is not None:
        signals["propensity_delta"] = round(decision.mean_propensity - comparison.mean_propensity, 4)
        signals["preferred_segment"] = (
            decision.segment_id if decision.mean_propensity >= comparison.mean_propensity else comparison.segment_id
        )
    return signals


class IntelligenceOrchestrator:
    """Direct-mode planner: route -> parallel fetch -> arbitration & freshness -> synthesize -> inline eval."""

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
        self,
        query: str,
        segment_id: str,
        top_k: int = 3,
        now: datetime | None = None,
        compare_segment_id: str | None = None,
        conversion_value: float | None = None,
        contact_cost: float | None = None,
    ) -> AgentRecommendation:
        spans: list[StageSpan] = []
        assumptions: list[str] = []
        decision: MLDecision | None = None
        comparison: MLDecision | None = None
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

        # 2. Fetch quantitative ML decision(s) and qualitative RAG evidence (concurrently when combined).
        def _fetch_ml(seg: str, stage_name: str = "ml_fetch") -> tuple[MLDecision | None, StageSpan, str | None]:
            t_ml = time.perf_counter()
            try:
                dec = self.ml.get_segment_decision(seg)
                return dec, StageSpan(stage=stage_name, status="ok", latency_ms=round((time.perf_counter() - t_ml) * 1000, 3), detail=seg), None
            except Exception as exc:  # noqa: BLE001 - degrade gracefully with explicit assumptions
                return (
                    None,
                    StageSpan(stage=stage_name, status="error", latency_ms=round((time.perf_counter() - t_ml) * 1000, 3), detail=type(exc).__name__),
                    f"ML_UNAVAILABLE({seg}): {type(exc).__name__}",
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

        need_ml = route in ("ml_only", "combined") or compare_segment_id is not None
        need_rag = route in ("rag_only", "combined")

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_ml = pool.submit(_fetch_ml, target_segment, "ml_fetch") if need_ml else None
            f_cmp = pool.submit(_fetch_ml, compare_segment_id, "ml_compare_fetch") if (need_ml and compare_segment_id) else None
            f_rag = pool.submit(_fetch_rag) if need_rag else None

            if f_ml is not None:
                decision, ml_span, ml_note = f_ml.result()
                spans.append(ml_span)
                if ml_note:
                    assumptions.append(ml_note)
            else:
                spans.append(StageSpan(stage="ml_fetch", status="skipped", latency_ms=0.0, detail=f"route={route}"))

            if f_cmp is not None:
                comparison, cmp_span, cmp_note = f_cmp.result()
                spans.append(cmp_span)
                if cmp_note:
                    assumptions.append(cmp_note)

            if f_rag is not None:
                docs, rag_span, rag_notes = f_rag.result()
                spans.append(rag_span)
                assumptions.extend(rag_notes)
            else:
                spans.append(StageSpan(stage="rag_fetch", status="skipped", latency_ms=0.0, detail=f"route={route}"))

        # 3. Compute cross-signal arbitration (unit economics + segment comparison) & enforce freshness.
        t0 = time.perf_counter()
        decision_signals = _compute_decision_signals(decision, comparison, conversion_value, contact_cost)
        if decision_signals.get("breakeven_prob") is not None and not decision_signals.get("mean_above_breakeven"):
            assumptions.append(
                f"UNIT_ECONOMICS_NEGATIVE: mean_propensity ({decision.mean_propensity:.2%}) < breakeven ({decision_signals['breakeven_prob']:.2%})."
            )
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

        # 4. Synthesize decision brief (deterministic template by default, or guarded LLM narrator).
        t0 = time.perf_counter()
        narrative, verified, rejected_nums, rejected_cites = grounded_narrative(
            query, decision, docs, self.narrator, comparison=comparison, signals=decision_signals
        )
        if rejected_nums:
            assumptions.append(f"NARRATOR_FALLBACK_NUMBERS: rejected ungrounded numbers {rejected_nums}.")
        if rejected_cites:
            assumptions.append(f"NARRATOR_FALLBACK_CITATIONS: rejected invalid citations {rejected_cites}.")
        spans.append(StageSpan(stage="synthesis", status="ok", latency_ms=round((time.perf_counter() - t0) * 1000, 3)))

        # 5. Run final inline evals on the exact string returned to the caller.
        t0 = time.perf_counter()
        num_ok, bad_nums = verify_numeric_grounding(
            narrative, decision, docs, comparison=comparison, signals=decision_signals
        )
        cite_ok, bad_cites = verify_citation_coverage(narrative, docs)
        inline_eval = InlineEvalResult(
            freshness_ok=freshness_ok,
            numeric_grounding_ok=num_ok,
            citation_coverage_ok=cite_ok,
            ungrounded_numbers=bad_nums,
            invalid_citations=bad_cites,
        )
        spans.append(StageSpan(stage="inline_eval", status="ok", latency_ms=round((time.perf_counter() - t0) * 1000, 3)))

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
            comparison_evidence=comparison.model_dump() if comparison else {},
            decision_signals=decision_signals,
            document_evidence=[d.model_dump() for d in docs],
            assumptions=assumptions,
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            grounding_verified=verified and num_ok and cite_ok,
            inline_eval=inline_eval,
            telemetry=spans,
        )
