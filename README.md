# Market Intelligence Systems

> A public portfolio of production-minded AI and ML systems for turning customer behavior and technical knowledge into defensible business decisions.

This repository is the architectural hub for a three-project portfolio. It is deliberately built around a fictional market-intelligence domain so every example is public, reproducible, and independent of proprietary data.

## The portfolio

| System | Focus | Demonstrates |
| --- | --- | --- |
| [ML Intelligence Platform](projects/ml-intelligence-platform) | Propensity prediction and decisioning | Temporal validation, model operations, explainability |
| [Production RAG Platform](https://github.com/apartin2/cpu-hybrid-rag) | Evidence-grounded technical knowledge | Hybrid retrieval (BM25 + ONNX dense + RRF + rerank), tiered OCR, eval |
| [Agent Interoperability Lab](docs/portfolio.md#3-agent-interoperability-lab) | Multi-agent decision workflows | MCP tools, A2A collaboration, observability |

```mermaid
flowchart TB
  P[Market Intelligence Systems]
  ML[ML Intelligence Platform\nPredictions and decisioning]
  RAG[Production RAG Platform\nEvidence and citations]
  AG[Agent Interoperability Lab\nOrchestration and synthesis]
  P --> ML
  P --> RAG
  P --> AG
  ML --> AG
  RAG --> AG
```

The intended story is simple: predictive ML establishes a decision signal; production RAG makes knowledge retrievable and auditable; agent interoperability composes both into a transparent recommendation.

## Design principles

- **Public by default:** use open data, public documentation, and synthetic examples only.
- **Evidence before fluency:** recommendations expose model evidence and document citations.
- **Evaluate components separately:** retrieval, generation, models, and orchestration each have explicit metrics.
- **Reproducible locally:** each system runs independently with a documented local path before cloud deployment is considered.
- **Production-shaped, not production-claimed:** interfaces, tests, observability, and failure modes matter more than unnecessary infrastructure.

## Start here

- Read the [portfolio design](docs/portfolio.md) for scope, project boundaries, and delivery sequence.
- Read the [shared contracts](docs/contracts.md) for the stable interfaces the agent layer will consume.
- Use the [implementation roadmap](docs/roadmap.md) as the initial GitHub Issues backlog.

## Status

This is the planning and architecture hub. Project 1 ([ML Intelligence Platform](projects/ml-intelligence-platform)) and Project 2 ([cpu-hybrid-rag](https://github.com/apartin2/cpu-hybrid-rag)) are active; Project 3 will compose them against the shared contracts.

## License

Released under the [MIT License](LICENSE).
