from datetime import UTC, datetime

from fastapi.testclient import TestClient

from agent_lab.api import create_app
from agent_lab.contracts import DocumentHit, MLDecision
from agent_lab.eval import run_agent_eval
from agent_lab.guardrails import verify_citation_coverage, verify_numeric_grounding
from agent_lab.orchestrator import IntelligenceOrchestrator
from agent_lab.router import IntentRouter, StructuredLLMRouter


class _FakeML:
    def __init__(self, as_of: str = "2026-12-01T00:00:00Z", fail: bool = False) -> None:
        self.as_of = as_of
        self.fail = fail
        self.last_segment_id: str | None = None

    def get_segment_decision(self, segment_id: str) -> MLDecision:
        self.last_segment_id = segment_id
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


class _FakeRAG:
    def __init__(self, hits: list[DocumentHit] | None = None, fail: bool = False) -> None:
        self.fail = fail
        self.hits = hits if hits is not None else [
            DocumentHit(
                document_id="doc-1",
                title="outreach-playbook.pdf",
                excerpt="Prioritize segments with mean propensity above 0.70 using calibrated scores.",
                score=0.92,
                page=4,
            )
        ]

    def search(self, query: str, top_k: int = 3) -> list[DocumentHit]:
        if self.fail:
            raise RuntimeError("rag down")
        return self.hits[:top_k]


class _HallucinatingNumberNarrator:
    def narrate(self, query: str, decision: MLDecision | None, docs: list[DocumentHit]) -> str:
        return "Target high_value immediately; expected lift is 89.5% with 99.9% certainty."


class _HallucinatingCitationNarrator:
    def narrate(self, query: str, decision: MLDecision | None, docs: list[DocumentHit]) -> str:
        return "Per [fabricated-doc-99], prioritize high_value."


def test_intent_router_paraphrases_and_uncertainty_fallback():
    router = IntentRouter()
    r_ml = router.route("How likely are developing customers to convert next month?")
    assert r_ml.route == "ml_only" and r_ml.segment_id == "developing"

    r_rag = router.route("Find our compliance documentation on governance and fairness.")
    assert r_rag.route == "rag_only"

    # Completely ambiguous query should safely fall back to `combined`
    r_ambig = router.route("hello")
    assert r_ambig.route == "combined" and r_ambig.method == "fallback"


def test_structured_llm_router_and_malformed_json_fallback():
    valid_json = '{"route":"ml_only","segment_id":"at_risk","confidence":0.91,"method":"llm_structured","rationale":"asks score"}'
    r_ok = StructuredLLMRouter(lambda _: valid_json).route("check at risk")
    assert r_ok.route == "ml_only" and r_ok.segment_id == "at_risk" and r_ok.method == "llm_structured"

    r_bad = StructuredLLMRouter(lambda _: "not valid json").route("What does the NIST playbook say?")
    assert r_bad.route == "rag_only" and "fallback" in r_bad.rationale


def test_combined_grounded_recommendation_and_telemetry():
    ml = _FakeML()
    orch = IntelligenceOrchestrator(ml, _FakeRAG())
    res = orch.ask(
        "Should we launch outreach for growth accounts given scores and policy rules?",
        "high_value",
        now=datetime(2026, 12, 10, tzinfo=UTC),
    )
    assert res.route == "combined"
    assert ml.last_segment_id == "growth_accounts"  # resolved from query text
    assert res.confidence == "high"
    assert res.grounding_verified is True
    assert res.inline_eval.numeric_grounding_ok and res.inline_eval.citation_coverage_ok
    assert [s.stage for s in res.telemetry] == [
        "route",
        "ml_fetch",
        "rag_fetch",
        "freshness_gate",
        "synthesis",
        "inline_eval",
    ]
    assert all(s.status == "ok" for s in res.telemetry)


def test_router_skips_unused_backend():
    orch = IntelligenceOrchestrator(_FakeML(fail=True), _FakeRAG())
    res = orch.ask("Find our compliance documentation on governance.", "high_value", now=datetime(2026, 12, 10, tzinfo=UTC))
    assert res.route == "rag_only"
    assert res.confidence == "high"
    ml_span = next(s for s in res.telemetry if s.stage == "ml_fetch")
    assert ml_span.status == "skipped"


def test_stale_model_downgrades_confidence():
    orch = IntelligenceOrchestrator(_FakeML(as_of="2026-09-01T00:00:00Z"), _FakeRAG(), max_age_days=30)
    res = orch.ask("Should we launch outreach for high_value given scores and policy rules?", "high_value", now=datetime(2026, 12, 10, tzinfo=UTC))
    assert res.confidence == "qualified"
    assert res.inline_eval.freshness_ok is False
    assert any(a.startswith("STALE_MODEL_ARTIFACT") for a in res.assumptions)


def test_graceful_degradation_when_backends_fail():
    orch = IntelligenceOrchestrator(_FakeML(fail=True), _FakeRAG(fail=True))
    res = orch.ask("Should we launch outreach for high_value given scores and policy rules?", "high_value")
    assert res.confidence == "insufficient_evidence"
    assert any(a.startswith("ML_UNAVAILABLE") for a in res.assumptions)
    assert any(a.startswith("RAG_UNAVAILABLE") for a in res.assumptions)


def test_hallucinated_numbers_and_citations_trigger_fallback():
    dec = _FakeML().get_segment_decision("high_value")
    docs = _FakeRAG().search("x")
    ok, bad = verify_numeric_grounding("Lift is 89.5%.", dec, docs)
    assert not ok and "89.5%" in bad

    c_ok, c_bad = verify_citation_coverage("See [fake-123].", docs)
    assert not c_ok and "fake-123" in c_bad

    orch1 = IntelligenceOrchestrator(_FakeML(), _FakeRAG(), narrator=_HallucinatingNumberNarrator())
    r1 = orch1.ask("Should we launch outreach for high_value given scores and policy rules?", "high_value", now=datetime(2026, 12, 10, tzinfo=UTC))
    assert r1.grounding_verified and "89.5%" not in r1.recommendation
    assert any(a.startswith("NARRATOR_FALLBACK_NUMBERS") for a in r1.assumptions)

    orch2 = IntelligenceOrchestrator(_FakeML(), _FakeRAG(), narrator=_HallucinatingCitationNarrator())
    r2 = orch2.ask("Should we launch outreach for high_value given scores and policy rules?", "high_value", now=datetime(2026, 12, 10, tzinfo=UTC))
    assert r2.grounding_verified and "fabricated-doc-99" not in r2.recommendation
    assert any(a.startswith("NARRATOR_FALLBACK_CITATIONS") for a in r2.assumptions)


def test_offline_agent_eval_passes():
    rep = run_agent_eval()
    assert rep["route_accuracy"] == 1.0
    assert rep["segment_accuracy"] == 1.0
    assert rep["confidence_accuracy"] == 1.0
    assert rep["grounding_pass_rate"] == 1.0
    assert rep["citation_pass_rate"] == 1.0


def test_api_ask_endpoint():
    orch = IntelligenceOrchestrator(_FakeML(), _FakeRAG())
    client = TestClient(create_app(orchestrator=orch))
    assert client.get("/health").status_code == 200
    r = client.post(
        "/v1/ask",
        json={"query": "Should we launch outreach for high_value given scores and policy rules?", "segment_id": "high_value"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["grounding_verified"] is True
    assert len(body["telemetry"]) == 6


def test_rare_event_probability_formatting_stays_grounded():
    class _RareML(_FakeML):
        def get_segment_decision(self, segment_id: str) -> MLDecision:
            d = super().get_segment_decision(segment_id)
            return d.model_copy(update={"mean_propensity": 0.0035, "top_decile_propensity": 0.0028})

    orch = IntelligenceOrchestrator(_RareML(), _FakeRAG())
    res = orch.ask(
        "Should we launch outreach for high_value given scores and policy rules?",
        "high_value",
        now=datetime(2026, 12, 10, tzinfo=UTC),
    )
    assert "0.35%" in res.recommendation and "0.28%" in res.recommendation
    assert res.grounding_verified is True


def test_hex_chunk_ids_starting_with_digits_do_not_trigger_numeric_false_positives():
    class _HexRAG(_FakeRAG):
        def search(self, query: str, top_k: int = 3) -> list[DocumentHit]:
            return [
                DocumentHit(
                    document_id="3ceb82cc5727-95",
                    title="nist-ai-rmf-1.0.pdf",
                    excerpt="Risk profile guidance.",
                    score=0.027,
                    page=38,
                )
            ]

    orch = IntelligenceOrchestrator(_FakeML(), _HexRAG())
    res = orch.ask(
        "Should we launch outreach for high_value given scores and policy rules?",
        "high_value",
        now=datetime(2026, 12, 10, tzinfo=UTC),
    )
    assert res.grounding_verified is True
    assert res.inline_eval.numeric_grounding_ok is True
    assert res.inline_eval.ungrounded_numbers == []


def test_cross_signal_unit_economics_and_segment_comparison():
    class _TwoSegML(_FakeML):
        def get_segment_decision(self, segment_id: str) -> MLDecision:
            d = super().get_segment_decision(segment_id)
            if segment_id == "developing":
                return d.model_copy(update={"population": 25000, "mean_propensity": 0.0018, "top_decile_propensity": 0.0021})
            return d.model_copy(update={"population": 10599, "mean_propensity": 0.0035, "top_decile_propensity": 0.0028})

    orch = IntelligenceOrchestrator(_TwoSegML(), _FakeRAG())
    res = orch.ask(
        "Should we launch outreach for high_value given scores and policy rules?",
        "high_value",
        now=datetime(2026, 12, 10, tzinfo=UTC),
        compare_segment_id="developing",
        conversion_value=120.0,
        contact_cost=0.50,
    )
    assert res.grounding_verified is True
    assert res.decision_signals["breakeven_prob"] == 0.0042
    assert res.decision_signals["mean_above_breakeven"] is False
    assert res.decision_signals["preferred_segment"] == "high_value"
    assert "EV-negative" in res.recommendation
    assert "developing" in res.recommendation
    assert any(a.startswith("UNIT_ECONOMICS_NEGATIVE") for a in res.assumptions)
