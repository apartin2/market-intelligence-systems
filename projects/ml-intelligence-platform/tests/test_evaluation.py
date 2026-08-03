import pandas as pd
import pytest

from ml_intelligence.evaluation import ranking_metrics


def test_ranking_metrics_measure_outreach_budget() -> None:
    scored = pd.DataFrame(
        {
            "customer_id": ["a", "b", "c", "d"],
            "purchase_probability": [0.9, 0.8, 0.2, 0.1],
            "purchased_in_horizon": [1, 0, 1, 0],
        }
    )
    metrics = ranking_metrics(scored, fractions=(0.5,))
    assert metrics["base_rate"] == 0.5
    assert metrics["ranking"]["50pct"] == {
        "k": 2,
        "precision_at_k": 0.5,
        "recall_at_k": 0.5,
        "lift_at_k": 1.0,
    }


def test_ranking_metrics_rejects_single_class_labels() -> None:
    scored = pd.DataFrame(
        {"customer_id": ["a"], "purchase_probability": [0.9], "purchased_in_horizon": [0]}
    )
    with pytest.raises(ValueError, match="both positive and negative"):
        ranking_metrics(scored)
