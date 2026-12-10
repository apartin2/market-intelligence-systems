import numpy as np
import pandas as pd

from ml_intelligence.calibration import (
    audit_feature_leakage,
    calibration_report,
    fit_calibrated_gbdt,
)
from ml_intelligence.survival import (
    build_interpurchase_durations,
    empirical_lapse_horizon,
    kaplan_meier_curve,
)


def test_kaplan_meier_exact():
    # Standard textbook check: times [2, 3, 5], events [1, 0, 1] -> S(2)=2/3, S(5)=0
    curve = kaplan_meier_curve([2, 3, 5], [1, 0, 1])
    assert curve.loc[curve["time"] == 2, "survival"].iloc[0] == round(2 / 3, 6)
    assert curve.loc[curve["time"] == 5, "survival"].iloc[0] == 0.0
    assert empirical_lapse_horizon(curve, target_survival=0.25) == 5.0


def test_interpurchase_durations_respects_as_of():
    tx = pd.DataFrame(
        [
            {"customer_id": "c1", "transaction_id": "t1", "timestamp": "2024-01-01T00:00:00Z"},
            {"customer_id": "c1", "transaction_id": "t2", "timestamp": "2024-01-11T00:00:00Z"},
            {"customer_id": "c1", "transaction_id": "t3", "timestamp": "2024-03-01T00:00:00Z"},
        ]
    )
    dur = build_interpurchase_durations(tx, "2024-02-01T00:00:00Z")
    # t3 is after as_of, so we have 1 completed gap (10d, observed=1) and 1 open gap (21d, observed=0)
    assert list(dur["duration_days"]) == [10, 21]
    assert list(dur["observed"]) == [1, 0]


def test_leakage_audit_flags_perfect_feature():
    features = pd.DataFrame({"customer_id": [f"c{i}" for i in range(10)], "f_ok": np.arange(10), "f_leak": [0]*5 + [1]*5})
    features["f_ok"] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    labels = pd.DataFrame({"customer_id": [f"c{i}" for i in range(10)], "purchased_in_horizon": [0]*5 + [1]*5})
    findings = audit_feature_leakage(features, labels, ["f_ok", "f_leak"])
    assert any(f.feature == "f_leak" and f.reason == "suspicious_univariate_auc" for f in findings)


def test_calibrated_gbdt_and_calibration_report():
    rng = np.random.default_rng(7)
    n = 40
    feats = pd.DataFrame(
        {
            "customer_id": [f"c{i}" for i in range(n)],
            "frequency": rng.integers(1, 10, size=n),
            "monetary_value": rng.uniform(20, 500, size=n),
            "average_order_value": rng.uniform(10, 100, size=n),
            "category_diversity": rng.integers(1, 5, size=n),
            "days_since_last_purchase": rng.integers(1, 60, size=n),
        }
    )
    y = (feats["frequency"] + (60 - feats["days_since_last_purchase"]) / 10 > 7).astype(int)
    labels = pd.DataFrame({"customer_id": feats["customer_id"], "purchased_in_horizon": y})
    model = fit_calibrated_gbdt(feats, labels, as_of="2024-02-01T00:00:00Z", feature_set="baseline")
    probs = model.pipeline.predict_proba(feats[model.feature_columns])[:, 1]
    rep = calibration_report(y, probs)
    assert 0.0 <= rep["ece_10bin"] <= 1.0
    assert 0.0 <= rep["brier_score"] <= 1.0
