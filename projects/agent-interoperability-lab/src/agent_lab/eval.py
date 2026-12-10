"""Offline golden-scenario evaluation harness for routing, guardrails, and stage telemetry."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from .contracts import DocumentHit, MLDecision, RouteKind
from .orchestrator import IntelligenceOrchestrator

_NOW = datetime(2026, 12, 10, tzinfo=UTC)


@dataclass
class Scenario:
    name: str
    query: str
    segment_id: str
    expected_route: RouteKind
    expected_confidence: str
    ml_fail: bool = False
    rag_fail: bool = False
    as_of: str = "2026-12-01T00:00:00Z"
    hallucinate: str | None = None  # "number" | "citation" | None


class _MockML:
    def __init__(self, as_of: str, fail: bool) -> None:
        self.as_of = as_of
        self.fail = fail

    def get_segment_decision(self, segment_id: str) -> MLDecision:
        if self.fail:
            raise RuntimeError("ml down")
        return MLDecision(
            segment_id=segment_id,
            population=12450,
            mean_propensity=0.73,
            top_decile_propensity=0.94,
            recommendation="PRIORITIZE_OUTREACH",
            priority="HIGH",
            reason_codes=["recent_purchase_activity", "high_historical_spend"],
            model_version="2026.1",
            as_of=self.as_of,
        )


class _MockRAG:
    def __init__(self, fail: bool) -> None:
        self.fail = fail

    def search(self, query: str, top_k: int = 3) -> list[DocumentHit]:
        if self.fail:
            raise RuntimeError("rag down")
        return [
            DocumentHit(
                document_id="doc-1",
                title="outreach-playbook.pdf",
                excerpt="Prioritize segments with mean propensity above 0.70.",
                score=0.92,
                page=4,
            )
        ][:top_k]


class _AdversarialNarrator:
    def __init__(self, mode: str) -> None:
        self.mode = mode

    def narrate(self, query: str, decision: MLDecision | None, docs: list[DocumentHit]) -> str:
        if self.mode == "number":
            return "Target segment now; expected lift is 88.4%."
        return "Target segment per [fake-doc-999] outreach guidelines."


SCENARIOS = [
    Scenario("ml_only_propensity", "What is the propensity score for high_value?", "high_value", "ml_only", "high"),
    Scenario("rag_only_policy", "What does the NIST AI RMF playbook say?", "high_value", "rag_only", "high"),
    Scenario("combined_decision", "Why prioritize high_value and what playbook backs it?", "high_value", "combined", "high"),
    Scenario("stale_model", "Why prioritize high_value?", "high_value", "combined", "qualified", as_of="2026-09-01T00:00:00Z"),
    Scenario("ml_down_degrades", "Why prioritize high_value?", "high_value", "combined", "qualified", ml_fail=True),
    Scenario("rag_down_degrades", "Why prioritize high_value?", "high_value", "combined", "qualified", rag_fail=True),
    Scenario("both_down_abstain", "Why prioritize high_value?", "high_value", "combined", "insufficient_evidence", ml_fail=True, rag_fail=True),
    Scenario("reject_fake_number", "Why prioritize high_value?", "high_value", "combined", "high", hallucinate="number"),
    Scenario("reject_fake_citation", "Why prioritize high_value?", "high_value", "combined", "high", hallucinate="citation"),
]


def run_agent_eval() -> dict:
    route_hits = conf_hits = grounding_ok = cite_ok = 0
    latencies: list[float] = []
    rows = []

    for sc in SCENARIOS:
        narrator = _AdversarialNarrator(sc.hallucinate) if sc.hallucinate else None
        orch = IntelligenceOrchestrator(_MockML(sc.as_of, sc.ml_fail), _MockRAG(sc.rag_fail), narrator=narrator)
        t0 = time.perf_counter()
        res = orch.ask(sc.query, sc.segment_id, now=_NOW)
        ms = round((time.perf_counter() - t0) * 1000, 3)
        latencies.append(ms)

        r_ok = res.route == sc.expected_route
        c_ok = res.confidence == sc.expected_confidence
        route_hits += int(r_ok)
        conf_hits += int(c_ok)
        grounding_ok += int(res.inline_eval.numeric_grounding_ok)
        cite_ok += int(res.inline_eval.citation_coverage_ok)
        rows.append(
            {
                "scenario": sc.name,
                "route": res.route,
                "confidence": res.confidence,
                "grounding_ok": res.inline_eval.numeric_grounding_ok,
                "citation_ok": res.inline_eval.citation_coverage_ok,
                "stages": {s.stage: s.status for s in res.telemetry},
                "total_ms": ms,
            }
        )

    n = len(SCENARIOS)
    lat_s = sorted(latencies)
    return {
        "scenarios": n,
        "route_accuracy": round(route_hits / n, 3),
        "confidence_accuracy": round(conf_hits / n, 3),
        "grounding_pass_rate": round(grounding_ok / n, 3),
        "citation_pass_rate": round(cite_ok / n, 3),
        "p50_ms": round(statistics.median(lat_s), 3),
        "p95_ms": round(lat_s[min(n - 1, int(0.95 * n))], 3),
        "details": rows,
    }


def main() -> None:
    rep = run_agent_eval()
    print(f"=== Offline Agent Eval ({rep['scenarios']} scenarios) ===")
    print(
        f"route_acc={rep['route_accuracy']:.3f}  conf_acc={rep['confidence_accuracy']:.3f}  "
        f"grounding={rep['grounding_pass_rate']:.3f}  citations={rep['citation_pass_rate']:.3f}  "
        f"p50={rep['p50_ms']}ms  p95={rep['p95_ms']}ms"
    )
    for r in rep["details"]:
        print(f"  {r['scenario']:<22} route={r['route']:<8} conf={r['confidence']:<21} stages={r['stages']}")
    assert rep["route_accuracy"] == 1.0
    assert rep["confidence_accuracy"] == 1.0
    assert rep["grounding_pass_rate"] == 1.0
    assert rep["citation_pass_rate"] == 1.0


if __name__ == "__main__":
    main()
