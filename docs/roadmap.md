# Initial implementation roadmap

Create these as GitHub Issues, keeping each issue independently reviewable. The work is intentionally ordered to produce a usable vertical slice early.

## Milestone 1 — Portfolio foundation

- [ ] Add repository social preview and concise GitHub description.
- [ ] Create the three project repositories and link them from this hub.
- [ ] Add a profile README that summarizes the portfolio and links to each project.

## Milestone 2 — ML Intelligence Platform

- [ ] Select and document an open dataset plus license and provenance.
- [ ] Define the prediction target, observation window, and decision window.
- [ ] Add schema checks and data-quality tests.
- [ ] Build leak-safe customer feature generation.
- [ ] Implement forward-chaining train, validation, and test splits.
- [ ] Train and report a logistic-regression baseline.
- [ ] Train and compare a LightGBM candidate.
- [ ] Add calibration, lift, and Precision@K reporting.
- [ ] Generate model reason codes and decision priorities.
- [ ] Serve segment decisions through a versioned FastAPI endpoint.
- [ ] Containerize the local service and add CI.

## Milestone 3 — Production RAG Platform

- [ ] Select public documentation sources and record versions/licenses.
- [ ] Implement parsing, normalization, chunking, and metadata enrichment.
- [ ] Build a versioned evaluation set with expected documents.
- [ ] Implement BM25 retrieval and deterministic retrieval metrics.
- [ ] Add vector retrieval and compare against BM25.
- [ ] Add hybrid retrieval with reciprocal-rank fusion.
- [ ] Add reranking and publish the experiment table.
- [ ] Return source-preserving citations from the API.
- [ ] Add generation evaluation, tracing, and failure-mode tests.

## Milestone 4 — Agent Interoperability Lab

- [ ] Implement a direct-mode planner against mock ML and RAG contracts.
- [ ] Implement a synthesis response that preserves evidence and assumptions.
- [ ] Expose ML and RAG capabilities as MCP tools/resources.
- [ ] Add A2A knowledge and ML agent interfaces.
- [ ] Define cross-mode scenarios and benchmarks.
- [ ] Publish latency, cost, reliability, and failure-mode comparisons.
