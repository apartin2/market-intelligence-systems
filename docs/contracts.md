# Shared contracts

These contracts are intentionally small, versioned at the API boundary, and independent of a particular model, vector store, or agent framework.

## ML decision contract

`POST /v1/segments/{segment_id}/decision`

```json
{
  "segment_id": "growth_accounts",
  "population": 12450,
  "mean_propensity": 0.73,
  "top_decile_propensity": 0.94,
  "recommendation": "PRIORITIZE_OUTREACH",
  "priority": "HIGH",
  "reason_codes": [
    "recent_purchase_activity",
    "high_historical_spend",
    "increasing_purchase_frequency"
  ],
  "model_version": "2026.1",
  "as_of": "2026-01-31T00:00:00Z"
}
```

`as_of` is required so downstream consumers can reason about freshness. Reason codes are explanation aids, not causal claims.

## Knowledge evidence contract

`POST /v1/search`

```json
{
  "query": "How should rollout risk be managed for Product X?",
  "filters": {"source": "example-docs", "version": "v1"},
  "results": [
    {
      "document_id": "docs/rollout-guide",
      "title": "Rollout guide",
      "excerpt": "...",
      "citation_url": "https://example.invalid/docs/rollout-guide",
      "score": 0.92
    }
  ],
  "retrieval_config_version": "2026.1"
}
```

Search results retain document identity, version, and source URL. Generated answers must cite only returned evidence.

## Agent recommendation contract

```json
{
  "recommendation": "Target growth_accounts with Product X next quarter.",
  "confidence": "qualified",
  "model_evidence": {"decision_ref": "ml-decision:abc123"},
  "document_evidence": [{"document_id": "docs/rollout-guide"}],
  "assumptions": ["Product capacity is available"],
  "run_id": "run_01H..."
}
```

The agent must preserve uncertainty and assumptions rather than turn incomplete evidence into certainty.
