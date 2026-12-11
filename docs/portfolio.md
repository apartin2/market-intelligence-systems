# Portfolio design

## Shared domain

The systems model a fictional B2B market-intelligence company. Its users decide which customer segments to prioritize and which products or playbooks best support that decision. The domain is intentionally generic: no employer data, internal documents, customer identifiers, or proprietary business rules belong here.

## 1. ML Intelligence Platform

**Question answered:** Which customers or segments are most likely to purchase in the next decision window, and why?

The project uses an open retail dataset such as UCI Online Retail or Olist. It constructs customer-level RFM, behavioral, and temporal features from transactions, then predicts a clearly defined purchase outcome.

| Area | Initial choice |
| --- | --- |
| Baseline | Logistic regression |
| Candidate model | LightGBM |
| Validation | Forward-looking temporal split |
| Metrics | ROC-AUC, PR-AUC, Precision@K, calibration, lift |
| Serving | FastAPI with a versioned model artifact |
| Decisioning | Priority, segment, and human-readable reason codes |

The key constraint is temporal integrity: features must only use information available before the prediction cutoff. Random transaction splits are explicitly out of scope.

## 2. Production RAG Platform

**Question answered:** What public technical evidence supports a recommendation or implementation choice?

The corpus consists of versioned open-source documentation. The retrieval pipeline supports metadata filtering, BM25, vector search, reciprocal-rank fusion, reranking, and cited answers.

| Evaluation layer | Measures |
| --- | --- |
| Retrieval | Recall@K, MRR, NDCG |
| Answer quality | Faithfulness, relevance, citation correctness |
| Operations | Latency, token usage, cost, failure rate |

The evaluation set is manually curated and versioned. Deterministic retrieval metrics remain the primary regression guardrail; LLM judging is supplemental.

## 3. Agent Interoperability Lab

**Question answered:** How should autonomous components combine predictive signals and documented evidence into a recommendation?

The lab consumes the two platforms through stable contracts. A planner delegates to a knowledge agent and an ML agent; a synthesis step returns a decision with both evidence types attached.

- **Direct HTTP** is the control: the planner calls platform APIs without an orchestration framework or tool protocol.
- **LangChain tools** wraps the same Pydantic contracts in an orchestration framework.
- **MCP** exposes tools and resources through a standardized tool-interoperability protocol.
- **A2A** (separate experiment) models agent-to-agent collaboration when multiple autonomous agents coordinate.

The same scenario will be benchmarked across Direct HTTP, LangChain, and MCP for latency, token cost, reliability, complexity, and failure modes.

## Delivery sequence

1. Implement the ML platform through locally reproducible inference and evaluation.
2. Implement RAG retrieval and evaluation before adding generation sophistication.
3. Build the agent lab against stable contracts, beginning with Direct HTTP mode.
4. Add LangChain and MCP adapters (and A2A separately) only when their comparison is meaningful.
