from datetime import UTC, datetime

from fastapi.testclient import TestClient

from agent_lab.api import create_app
from agent_lab.contracts import DocumentHit, MLDecision
from agent_lab.guardrails import verify_numeric_grounding
from agent_lab.orchestrator import IntelligenceOrchestrator


class _FakeML:
    def __init__(self, as_of: str = "2026-12-01T00:00:00Z", fail: bool = False) -> None:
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


class _HallucinatingNarrator:
    def narrate(self, query: str, decision: MLDecision | None, docs: list[DocumentHit]) -> str:
        # Invents 89.5% which does not appear in MLDecision or DocumentHit
        return "Target high_value immediately; expected lift is 89.5% with 99.9% certainty."


def test_combined_grounded_recommendation():
    orch = IntelligenceOrchestrator(_FakeML(), _FakeRAG())
    res = orch.ask(
        "Why prioritize high_value?",
        "high_value",
        now=datetime(2026, 12, 10, tzinfo=UTC),
    )
    assert res.confidence == "high"
    assert res.grounding_verified is True
    assert "73.0%" in res.recommendation
    assert "doc-1" in res.recommendation
    assert res.assumptions == []


def test_stale_model_downgrades_confidence():
    orch = IntelligenceOrchestrator(_FakeML(as_of="2026-09-01T00:00:00Z"), _FakeRAG(), max_age_days=30)
    res = orch.ask("Status?", "high_value", now=datetime(2026, 12, 10, tzinfo=UTC))
    assert res.confidence == "qualified"
    assert any(a.startswith("STALE_MODEL_ARTIFACT") for a in res.assumptions)


def test_graceful_degradation_when_backends_fail():
    orch = IntelligenceOrchestrator(_FakeML(fail=True), _FakeRAG(fail=True))
    res = orch.ask("Anything?", "high_value")
    assert res.confidence == "insufficient_evidence"
    assert any(a.startswith("ML_UNAVAILABLE") for a in res.assumptions)
    assert any(a.startswith("RAG_UNAVAILABLE") for a in res.assumptions)


def test_hallucinated_numbers_trigger_fallback():
    dec = _FakeML().get_segment_decision("high_value")
    docs = _FakeRAG().search("x")
    ok, bad = verify_numeric_grounding("Lift is 89.5%.", dec, docs)
    assert not ok and "89.5%" in bad

    orch = IntelligenceOrchestrator(_FakeML(), _FakeRAG(), narrator=_HallucinatingNarrator())
    res = orch.ask("Why?", "high_value", now=datetime(2026, 12, 10, tzinfo=UTC))
    assert res.grounding_verified is True
    assert "89.5%" not in res.recommendation
    assert any(a.startswith("NARRATOR_FALLBACK") for a in res.assumptions)


def test_api_ask_endpoint():
    orch = IntelligenceOrchestrator(_FakeML(), _FakeRAG())
    client = TestClient(create_app(orchestrator=orch))
    assert client.get("/health").status_code == 200
    r = client.post("/v1/ask", json={"query": "Should we target high_value?", "segment_id": "high_value"})
    assert r.status_code == 200
    body = r.json()
    assert body["grounding_verified"] is True
    assert body["model_evidence"]["segment_id"] == "high_value"
