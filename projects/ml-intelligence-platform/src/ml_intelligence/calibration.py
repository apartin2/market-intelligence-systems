from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from .model import FEATURE_SETS, TrainedModel


@dataclass
class LeakageFinding:
    feature: str
    reason: str
    value: float


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 6)


def calibration_report(y_true: pd.Series | np.ndarray, y_prob: pd.Series | np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    return {
        "brier_score": round(float(brier_score_loss(yt, yp)), 6),
        "ece_10bin": expected_calibration_error(yt, yp, n_bins=10),
        "mean_predicted": round(float(np.mean(yp)), 6),
        "observed_rate": round(float(np.mean(yt)), 6),
    }


def audit_feature_leakage(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    feature_columns: list[str],
    auc_threshold: float = 0.98,
) -> list[LeakageFinding]:
    """Flag features with near-deterministic univariate AUC (classic target/future leakage signal)."""
    merged = features.merge(labels, on="customer_id", validate="one_to_one")
    y = merged["purchased_in_horizon"].to_numpy()
    if len(np.unique(y)) < 2:
        return []
    findings: list[LeakageFinding] = []
    for col in feature_columns:
        vals = merged[col].to_numpy(dtype=float)
        if np.all(np.isnan(vals)) or np.nanstd(vals) == 0:
            findings.append(LeakageFinding(col, "zero_variance_or_all_nan", 0.0))
            continue
        auc = float(roc_auc_score(y, np.nan_to_num(vals, nan=0.0)))
        auc = max(auc, 1.0 - auc)
        if auc >= auc_threshold:
            findings.append(LeakageFinding(col, "suspicious_univariate_auc", round(auc, 4)))
    return findings


def fit_calibrated_gbdt(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    as_of: str,
    model_version: str = "0.2.0",
    feature_set: str = "behavioral",
    method: str = "isotonic",
) -> TrainedModel:
    """Fit a HistGradientBoosting challenger wrapped with probability calibration."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    if method not in ("isotonic", "sigmoid"):
        raise ValueError("method must be 'isotonic' or 'sigmoid'")
    feature_columns = FEATURE_SETS[feature_set]
    training = features.merge(labels, on="customer_id", validate="one_to_one")
    counts = training["purchased_in_horizon"].value_counts()
    if len(counts) < 2:
        raise ValueError("Training labels require both positive and negative examples")

    n_splits = min(3, int(counts.min()))
    base = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=100, random_state=42)
    if n_splits >= 2:
        clf = CalibratedClassifierCV(base, method=method, cv=n_splits)
        clf.fit(training[feature_columns], training["purchased_in_horizon"])
    else:
        base.fit(training[feature_columns], training["purchased_in_horizon"])
        clf = base
    return TrainedModel(
        pipeline=clf,  # exposes predict_proba
        model_version=model_version,
        as_of=as_of,
        feature_set=feature_set,
        feature_columns=feature_columns,
    )
