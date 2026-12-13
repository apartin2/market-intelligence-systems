from __future__ import annotations

import os

from fastapi import FastAPI

from .clients import HttpMLClient, HttpRAGClient
from .contracts import AgentRecommendation, AskRequest
from .orchestrator import IntelligenceOrchestrator


def create_app(orchestrator: IntelligenceOrchestrator | None = None) -> FastAPI:
    app = FastAPI(title="Agent Interoperability Lab", version="0.1.0")
    orch = orchestrator or IntelligenceOrchestrator(
        ml_client=HttpMLClient(os.getenv("ML_SERVICE_URL", "http://127.0.0.1:8001")),
        rag_client=HttpRAGClient(
            os.getenv("RAG_SERVICE_URL", "http://127.0.0.1:8000"),
            api_key=os.getenv("RAG_API_KEY", "change-me"),
        ),
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ask", response_model=AgentRecommendation)
    def ask(req: AskRequest) -> AgentRecommendation:
        return orch.ask(
            req.query,
            req.segment_id,
            top_k=req.top_k,
            compare_segment_id=req.compare_segment_id,
            conversion_value=req.conversion_value,
            contact_cost=req.contact_cost,
        )

    return app


app = create_app()
