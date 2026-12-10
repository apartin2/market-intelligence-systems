# Agent Interoperability Lab

Grounded intelligence layer composing **ML propensity decisions** (`ml-intelligence-platform`) and **hybrid RAG evidence** (`cpu-hybrid-rag`) behind the shared `AgentRecommendation` contract ([docs/contracts.md](../../docs/contracts.md)).

## Architecture

```
POST /v1/ask
  │
  ▼
IntentRouter (TF-IDF + ComplementNB + uncertainty gate → RouteDecision)
  ├── ml_only  ──► HttpMLClient  ──► ml-intelligence-platform (/v1/segments/{id}/decision)
  ├── rag_only ──► HttpRAGClient ──► cpu-hybrid-rag (/query, retrieval-only)
  └── combined ──► both
  │
  ▼
Inline Guardrails
  ├── check_freshness(as_of)        → downgrades stale artifacts
  ├── verify_numeric_grounding()    → rejects any number absent from ML/RAG evidence
  └── verify_citation_coverage()    → rejects any fabricated [doc_id] citation
  │
  ▼
AgentRecommendation (route_decision, inline_eval, telemetry: StageSpan[], assumptions, run_id)
```

## Design choices
- **No regex routing:** `IntentRouter` uses a TF-IDF (1–2 gram) + ComplementNB classifier with an explicit confidence/margin gate that safely falls back to `combined` when uncertain, plus entity resolution for segment names. `StructuredLLMRouter` provides a Pydantic-validated adapter for LangChain/Bedrock/Gemini with deterministic fallback.
- **Pydantic barriers around tools:** Every tool input/output and inline check is schema-validated; any LLM prose that invents a number or citation is automatically rejected in favor of template synthesis.

## Quick start

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m agent_lab.eval          # held-out routing, guardrail, and telemetry harness
uvicorn agent_lab.api:app --factory --port 8002
```
