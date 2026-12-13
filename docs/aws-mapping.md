# Mapping the Local 3-Service Portfolio to Production AWS

The local portfolio runs three bounded FastAPI services plus a Next.js BFF:

- `ml-intelligence-platform` (`:8011`) — calibrated repeat-purchase propensity, survival curves, and segment decisions
- `cpu-hybrid-rag` (`:8012`) — hybrid BM25 + dense retrieval, tiered OCR, and document evidence
- `agent-interoperability-lab` (`:8013`) — query routing, cross-signal arbitration, inline grounding checks, and Direct / LangChain / MCP adapters

In production enterprise environments, each local boundary maps cleanly to managed AWS infrastructure without changing the Pydantic contracts (`MLDecision`, `DocumentHit`, `AgentRecommendation`).

## 1. Service & Auth Topology

| Local Component | Production AWS Equivalent | Purpose |
| :--- | :--- | :--- |
| Next.js BFF + cookie session | **Next.js on ECS Fargate** behind **EC2 ALB + Route 53** | Terminates TLS and authenticates users via **Microsoft Entra ID (OIDC)** before forwarding signed identity headers |
| `ml-intelligence-platform` (`:8011`) | **ECS Fargate service** (`internal` ALB / Cloud Map) | Serves precomputed segment scores and uplift/EV decisions with sub-10ms read latency |
| `cpu-hybrid-rag` (`:8012`) | **ECS Fargate service** + EFS/managed vector store | Serves hybrid BM25 + dense retrieval and citation metadata |
| `agent-interoperability-lab` (`:8013`) | **ECS Fargate service** | Orchestrates ML + RAG calls, enforces freshness/grounding, emits telemetry spans |

## 2. Data Flow, Training & Ingestion

| Local Mechanism | Production AWS Equivalent | Notes |
| :--- | :--- | :--- |
| `data/raw/` CSVs + local parquet/artifacts | **Amazon S3** (raw -> curated -> model artifacts) | Versioned buckets with lifecycle policies and immutable training snapshots |
| Local `scripts/train_olist.py` run | **Scheduled ECS / Batch training job** reading from **Amazon Redshift** + S3 | Produces calibrated model artifacts + `as_of` freshness metadata read by the ML service |
| Synchronous `/ingest` upload | **S3 upload + SQS event queue -> ECS worker** | Decouples heavy PDF/Tesseract OCR ingestion from interactive query latency |
| `LLM_PROVIDER=gemini` (optional narrator / vision fallback) | **Amazon Bedrock** (Claude / Nova / Titan via IAM task role) | Same `Narrator` / vision-fallback interface, zero static API keys in containers |

## 3. Interoperability Choice in Production

- **Same-VPC ECS services (`ml` <-> `orchestrator` <-> `rag`):** Use **Direct typed HTTP + Pydantic contracts** (`HttpMLClient`, `HttpRAGClient`). Adding LangChain tool wrappers or MCP framing between two internal services you already own adds serialization/validation overhead without new capability.
- **Model-driven tool selection inside one process:** Use **LangChain `StructuredTool`** (or native Bedrock tool-use schemas) when an LLM needs JSON-schema-validated tool arguments rather than fixed code orchestration.
- **Cross-team or external agent exposure:** Expose **MCP** (`FastMCP` over Streamable HTTP / SSE with OAuth/OIDC) at the boundary when external IDE agents, Claude Desktop, or partner workflows need standardized tool discovery (`list_tools`) without coupling to your internal FastAPI routes.
