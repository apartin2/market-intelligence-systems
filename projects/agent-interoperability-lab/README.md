# Agent Interoperability Lab

Grounded intelligence layer composing **ML decisions** (`ml-intelligence-platform`) and **hybrid RAG evidence** (`cpu-hybrid-rag`) behind the shared `AgentRecommendation` contract ([docs/contracts.md](../../docs/contracts.md)).

## Key Guardrails
- **Deterministic numbers, never LLM-invented:** `MLClient` fetches exact `mean_propensity`, `top_decile_propensity`, `reason_codes`, and `as_of`; `verify_numeric_grounding()` rejects any prose containing numbers absent from ML or RAG evidence and falls back to template synthesis.
- **Freshness & degradation gates:** stale `as_of` timestamps downgrade confidence to `"qualified"` (`STALE_MODEL_ARTIFACT`); missing ML/RAG responses degrade cleanly with explicit `assumptions`.

## Quick start
```bash
python -m pip install -e ".[dev]"
pytest -q
uvicorn agent_lab.api:app --factory --port 8002
```
