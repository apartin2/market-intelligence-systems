from __future__ import annotations

import math

import pandas as pd
from sklearn.metrics import average_precision_score


def _wilson_interval(successes: int, trials: int, z: float = 1.96) -> list[float]:
    """Return a 95% Wilson interval for a binomial proportion."""
    proportion = successes / trials
    denominator = 1 + z**2 / trials
    center = (proportion + z**2 / (2 * trials)) / denominator
    margin = z * math.sqrt((proportion * (1 - proportion) + z**2 / (4 * trials)) / trials) / denominator
    return [round(center - margin, 6), round(center + margin, 6)]


def ranking_metrics(scored_labels: pd.DataFrame, fractions: tuple[float, ...] = (0.01, 0.05, 0.10)) -> dict:
    """Evaluate a ranked outreach list against the observed purchase outcome."""
    required = {"customer_id", "purchase_probability", "purchased_in_horizon"}
    missing = required - set(scored_labels.columns)
    if missing:
        raise ValueError(f"Scored labels missing required columns: {sorted(missing)}")
    if scored_labels["purchased_in_horizon"].nunique() < 2:
        raise ValueError("Evaluation requires both positive and negative labels")

    ordered = scored_labels.sort_values(
        ["purchase_probability", "customer_id"], ascending=[False, True]
    ).reset_index(drop=True)
    population = len(ordered)
    positives = int(ordered["purchased_in_horizon"].sum())
    base_rate = positives / population
    ranking = {}
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError("Each ranking fraction must be in (0, 1]")
        k = max(1, math.ceil(population * fraction))
        selected_positives = int(ordered.head(k)["purchased_in_horizon"].sum())
        precision = selected_positives / k
        ranking[f"{int(fraction * 100)}pct"] = {
            "k": k,
            "precision_at_k": round(precision, 6),
            "precision_ci_95": _wilson_interval(selected_positives, k),
            "recall_at_k": round(selected_positives / positives, 6),
            "lift_at_k": round(precision / base_rate, 4),
        }
    return {
        "population": population,
        "positive_labels": positives,
        "base_rate": round(base_rate, 6),
        "pr_auc": round(float(average_precision_score(ordered["purchased_in_horizon"], ordered["purchase_probability"])), 6),
        "ranking": ranking,
    }
