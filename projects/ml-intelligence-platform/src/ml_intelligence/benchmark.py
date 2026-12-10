from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .calibration import audit_feature_leakage, calibration_report, fit_calibrated_gbdt
from .evaluation import ranking_metrics
from .features import assert_complete_label_horizon, build_customer_features, build_purchase_labels
from .model import FEATURE_SETS, TrainedModel, fit_baseline, score


def expected_value_policy(
    probabilities: np.ndarray | pd.Series,
    outcomes: np.ndarray | pd.Series,
    conversion_value: float = 120.0,
    contact_cost: float = 12.0,
) -> dict[str, float | int]:
    """Evaluate a decision-theoretic outreach policy: contact iff p_hat * V >= C."""
    if conversion_value <= 0 or contact_cost < 0:
        raise ValueError("conversion_value must be > 0 and contact_cost >= 0")
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    breakeven = contact_cost / conversion_value
    contacted = p >= breakeven
    n_contacted = int(np.sum(contacted))
    realized_ev = float(np.sum(y[contacted] * conversion_value - contact_cost)) if n_contacted else 0.0
    predicted_ev = float(np.sum(p[contacted] * conversion_value - contact_cost)) if n_contacted else 0.0
    return {
        "breakeven_prob": round(breakeven, 4),
        "contacted": n_contacted,
        "predicted_ev": round(predicted_ev, 2),
        "realized_ev": round(realized_ev, 2),
        "ev_gap": round(abs(predicted_ev - realized_ev), 2),
    }


def _fit_raw_gbdt(
    features: pd.DataFrame, labels: pd.DataFrame, as_of: str, feature_set: str
) -> TrainedModel:
    feature_columns = FEATURE_SETS[feature_set]
    training = features.merge(labels, on="customer_id", validate="one_to_one")
    clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=100, random_state=42)
    clf.fit(training[feature_columns], training["purchased_in_horizon"])
    return TrainedModel(
        pipeline=clf,
        model_version="0.2.0-raw",
        as_of=as_of,
        feature_set=feature_set,
        feature_columns=feature_columns,
    )


def run_oot_model_benchmark(
    transactions: pd.DataFrame,
    train_as_of: str,
    test_as_of: str,
    horizon_days: int = 30,
    feature_set: str = "behavioral",
    conversion_value: float = 120.0,
    contact_cost: float = 12.0,
) -> dict:
    """Compare baseline, raw GBDT, Platt-calibrated GBDT, and isotonic-calibrated GBDT out-of-time."""
    train_cutoff = pd.Timestamp(train_as_of)
    test_cutoff = pd.Timestamp(test_as_of)
    if test_cutoff <= train_cutoff + pd.Timedelta(f"{horizon_days} days"):
        raise ValueError("test_as_of must be after the complete training label horizon")
    assert_complete_label_horizon(transactions, train_as_of, horizon_days)
    assert_complete_label_horizon(transactions, test_as_of, horizon_days)

    tr_x = build_customer_features(transactions, train_as_of)
    tr_y = build_purchase_labels(transactions, train_as_of, horizon_days)
    te_x = build_customer_features(transactions, test_as_of)
    te_y = build_purchase_labels(transactions, test_as_of, horizon_days)

    leakage_findings = audit_feature_leakage(tr_x, tr_y, FEATURE_SETS[feature_set])
    candidates = {
        "logreg_baseline": fit_baseline(tr_x, tr_y, train_as_of, feature_set=feature_set),
        "gbdt_raw": _fit_raw_gbdt(tr_x, tr_y, train_as_of, feature_set=feature_set),
        "gbdt_sigmoid": fit_calibrated_gbdt(tr_x, tr_y, train_as_of, feature_set=feature_set, method="sigmoid"),
        "gbdt_isotonic": fit_calibrated_gbdt(tr_x, tr_y, train_as_of, feature_set=feature_set, method="isotonic"),
    }

    rows = []
    for name, mdl in candidates.items():
        scored = score(mdl, te_x).merge(te_y, on="customer_id", validate="one_to_one")
        rank = ranking_metrics(scored)
        cal = calibration_report(scored["purchased_in_horizon"], scored["purchase_probability"])
        ev = expected_value_policy(
            scored["purchase_probability"],
            scored["purchased_in_horizon"],
            conversion_value=conversion_value,
            contact_cost=contact_cost,
        )
        rows.append({"model": name, "pr_auc": rank["pr_auc"], "ranking": rank["ranking"], "calibration": cal, "ev": ev})

    return {
        "train_as_of": train_as_of,
        "test_as_of": test_as_of,
        "feature_set": feature_set,
        "leakage_findings": [{"feature": f.feature, "reason": f.reason, "value": f.value} for f in leakage_findings],
        "models": rows,
    }
