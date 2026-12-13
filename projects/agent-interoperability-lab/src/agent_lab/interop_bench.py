"""Cross-mode interoperability benchmark: Direct vs. LangChain Tools vs. MCP.

Measures steady-state per-request latency (p50/p95), cold initialization cost,
overhead relative to Direct calls, and guardrail parity across all 9 held-out
scenarios in `agent_lab.eval`.
"""

from __future__ import annotations

import json
import statistics
import time
from typing import Callable

from .adapters import (
    LangChainMLClient,
    LangChainRAGClient,
    MCPMLClient,
    MCPRAGClient,
    MCPSessionRunner,
    build_mcp_server,
)
from .eval import _NOW, SCENARIOS, Scenario, _AdversarialNarrator, _MockML, _MockRAG
from .orchestrator import IntelligenceOrchestrator
from .router import IntentRouter


def _build_orchestrator_direct(sc: Scenario, router: IntentRouter) -> tuple[IntelligenceOrchestrator, Callable[[], None]]:
    narrator = _AdversarialNarrator(sc.hallucinate) if sc.hallucinate else None
    orch = IntelligenceOrchestrator(
        _MockML(sc.as_of, sc.ml_fail),
        _MockRAG(sc.rag_fail),
        narrator=narrator,
        router=router,
    )
    return orch, (lambda: None)


def _build_orchestrator_langchain(sc: Scenario, router: IntentRouter) -> tuple[IntelligenceOrchestrator, Callable[[], None]]:
    narrator = _AdversarialNarrator(sc.hallucinate) if sc.hallucinate else None
    orch = IntelligenceOrchestrator(
        LangChainMLClient(_MockML(sc.as_of, sc.ml_fail)),
        LangChainRAGClient(_MockRAG(sc.rag_fail)),
        narrator=narrator,
        router=router,
    )
    return orch, (lambda: None)


def _build_orchestrator_mcp(sc: Scenario, router: IntentRouter) -> tuple[IntelligenceOrchestrator, Callable[[], None]]:
    narrator = _AdversarialNarrator(sc.hallucinate) if sc.hallucinate else None
    server = build_mcp_server(_MockML(sc.as_of, sc.ml_fail), _MockRAG(sc.rag_fail))
    runner = MCPSessionRunner(server).start()
    orch = IntelligenceOrchestrator(
        MCPMLClient(runner),
        MCPRAGClient(runner),
        narrator=narrator,
        router=router,
    )
    return orch, runner.close


def run_interop_benchmark(iterations: int = 10) -> dict:
    """Run all 9 held-out scenarios `iterations` times per mode and aggregate metrics."""
    shared_router = IntentRouter()  # Fit TF-IDF intent classifier once across all modes.

    builders = {
        "direct": _build_orchestrator_direct,
        "langchain_tools": _build_orchestrator_langchain,
        "mcp_inprocess": _build_orchestrator_mcp,
    }

    results: list[dict] = []
    direct_p50: float | None = None

    for mode, builder in builders.items():
        # Measure cold setup across all scenario bindings.
        t_init0 = time.perf_counter()
        bound: list[tuple[Scenario, IntelligenceOrchestrator, Callable[[], None]]] = []
        for sc in SCENARIOS:
            orch, cleanup = builder(sc, shared_router)
            bound.append((sc, orch, cleanup))
        cold_init_ms = round((time.perf_counter() - t_init0) * 1000, 3)

        try:
            # 1 warmup pass so thread pools / session buffers reach steady state.
            for sc, orch, _ in bound:
                orch.ask(sc.query, sc.segment_id, now=_NOW)

            latencies: list[float] = []
            route_hits = conf_hits = grounding_ok = cite_ok = total_runs = 0

            for _ in range(iterations):
                for sc, orch, _ in bound:
                    t0 = time.perf_counter()
                    res = orch.ask(sc.query, sc.segment_id, now=_NOW)
                    ms = (time.perf_counter() - t0) * 1000
                    latencies.append(ms)
                    total_runs += 1
                    route_hits += int(res.route == sc.expected_route)
                    conf_hits += int(res.confidence == sc.expected_confidence)
                    grounding_ok += int(res.inline_eval.numeric_grounding_ok)
                    cite_ok += int(res.inline_eval.citation_coverage_ok)

            lat_sorted = sorted(latencies)
            p50 = round(statistics.median(lat_sorted), 3)
            p95 = round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 3)
            if direct_p50 is None:
                direct_p50 = p50

            results.append(
                {
                    "mode": mode,
                    "runs": total_runs,
                    "cold_init_ms": cold_init_ms,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "overhead_vs_direct_ms": round(p50 - direct_p50, 3),
                    "route_accuracy": round(route_hits / total_runs, 3),
                    "confidence_accuracy": round(conf_hits / total_runs, 3),
                    "grounding_pass_rate": round(grounding_ok / total_runs, 3),
                    "citation_pass_rate": round(cite_ok / total_runs, 3),
                }
            )
        finally:
            for _, _, cleanup in bound:
                cleanup()

    return {"iterations_per_scenario": iterations, "scenarios": len(SCENARIOS), "modes": results}


def main() -> None:
    report = run_interop_benchmark(iterations=10)
    print(
        f"=== Interop Benchmark ({report['scenarios']} scenarios x "
        f"{report['iterations_per_scenario']} iterations) ==="
    )
    for row in report["modes"]:
        print(
            f"  {row['mode']:<16} runs={row['runs']:<3} init={row['cold_init_ms']:>7.3f}ms  "
            f"p50={row['p50_ms']:>6.3f}ms  p95={row['p95_ms']:>6.3f}ms  "
            f"overhead={row['overhead_vs_direct_ms']:>+6.3f}ms  "
            f"route={row['route_accuracy']:.3f}  grounding={row['grounding_pass_rate']:.3f}  "
            f"citations={row['citation_pass_rate']:.3f}"
        )
        assert row["route_accuracy"] == 1.0
        assert row["confidence_accuracy"] == 1.0
        assert row["grounding_pass_rate"] == 1.0
        assert row["citation_pass_rate"] == 1.0
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
