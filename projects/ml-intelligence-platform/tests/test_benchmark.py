import numpy as np
import pandas as pd

from ml_intelligence.benchmark import expected_value_policy, run_oot_model_benchmark


def _synthetic_transactions(n_customers: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    base = pd.Timestamp("2024-01-01T00:00:00Z")
    for i in range(n_customers):
        cid = f"c{i}"
        active = i % 3 != 0
        n_orders = int(rng.integers(2, 6)) if active else 1
        for j in range(n_orders):
            day = int(rng.integers(0, 120)) if active else int(rng.integers(0, 25))
            rows.append(
                {
                    "customer_id": cid,
                    "transaction_id": f"t-{i}-{j}",
                    "timestamp": (base + pd.Timedelta(days=day)).isoformat(),
                    "quantity": 1,
                    "price": float(rng.uniform(25, 150)),
                    "category": "cat_a" if j % 2 == 0 else "cat_b",
                }
            )
    return pd.DataFrame(rows)


def test_expected_value_policy_gates_on_breakeven():
    probs = np.array([0.05, 0.20, 0.50])
    outcomes = np.array([0, 0, 1])
    # breakeven = 12 / 120 = 0.10 -> contacts indices 1 and 2
    ev = expected_value_policy(probs, outcomes, conversion_value=120.0, contact_cost=12.0)
    assert ev["breakeven_prob"] == 0.1
    assert ev["contacted"] == 2
    assert ev["realized_ev"] == 96.0  # 1*120 - 2*12


def test_oot_model_benchmark_runs_end_to_end():
    tx = _synthetic_transactions(80)
    rep = run_oot_model_benchmark(
        tx,
        train_as_of="2024-02-01T00:00:00Z",
        test_as_of="2024-03-10T00:00:00Z",
        horizon_days=20,
        feature_set="baseline",
    )
    names = [m["model"] for m in rep["models"]]
    assert names == ["logreg_baseline", "gbdt_raw", "gbdt_sigmoid", "gbdt_isotonic"]
    for m in rep["models"]:
        assert 0.0 <= m["calibration"]["ece_10bin"] <= 1.0
        assert "realized_ev" in m["ev"]
