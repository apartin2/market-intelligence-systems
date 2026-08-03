from __future__ import annotations

import pandas as pd


def segment_decision(scores: pd.DataFrame, segment_id: str, model_version: str, as_of: str) -> dict:
    if scores.empty:
        raise ValueError("Cannot make a decision for an empty segment")
    mean_propensity = float(scores["purchase_probability"].mean())
    top_decile = float(scores["purchase_probability"].quantile(0.9))
    high = mean_propensity >= 0.60
    return {
        "segment_id": segment_id,
        "population": int(len(scores)),
        "mean_propensity": round(mean_propensity, 4),
        "top_decile_propensity": round(top_decile, 4),
        "recommendation": "PRIORITIZE_OUTREACH" if high else "NURTURE",
        "priority": "HIGH" if high else "MEDIUM",
        "reason_codes": [
            "high_historical_spend" if high else "moderate_purchase_intent",
            "recent_purchase_activity" if high else "monitor_for_new_activity",
        ],
        "model_version": model_version,
        "as_of": as_of,
    }
