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

## Interoperability Modes (`agent_lab.interop_bench`)

All three tool-binding modes sit behind the same `MLClient` and `RAGClient` protocols so routing, inline grounding, and telemetry behave identically:

| Mode | Implementation | Cold Init (9 bindings) | p50 Latency | p95 Latency | Overhead vs. Direct | Guardrail Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `direct` | Raw Python protocol / `HttpMLClient` | `0.032 ms` | `2.019 ms` | `2.446 ms` | `+0.000 ms` | `100%` (90/90) |
| `langchain_tools` | `langchain_core.tools.StructuredTool` | `0.244 ms` | `3.394 ms` | `4.254 ms` | `+1.375 ms` | `100%` (90/90) |
| `mcp_inprocess` | `FastMCP` + JSON-RPC `ClientSession` | `121.691 ms` | `8.480 ms` | `11.891 ms` | `+6.461 ms` | `100%` (90/90) |

See [docs/aws-mapping.md](../../docs/aws-mapping.md) for how these boundaries map to ECS Fargate, EC2 ALB + Entra OIDC, S3/SQS/Redshift, and AWS Bedrock.

## Quick start

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m agent_lab.eval            # held-out routing, guardrail, and telemetry harness
python -m agent_lab.interop_bench   # Direct vs. LangChain Tools vs. MCP benchmark
uvicorn agent_lab.api:app --port 8002
```
