from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASELINE_FEATURE_COLUMNS = [
    "frequency",
    "monetary_value",
    "average_order_value",
    "category_diversity",
    "days_since_last_purchase",
]

BEHAVIORAL_FEATURE_COLUMNS = BASELINE_FEATURE_COLUMNS + [
    "customer_tenure_days",
    "orders_last_30d",
    "spend_last_30d",
    "orders_last_90d",
    "spend_last_90d",
    "recent_spend_share_90d",
    "category_spend_concentration",
]

FEATURE_SETS = {"baseline": BASELINE_FEATURE_COLUMNS, "behavioral": BEHAVIORAL_FEATURE_COLUMNS}


@dataclass
class TrainedModel:
    pipeline: Pipeline
    model_version: str
    as_of: str
    feature_set: str
    feature_columns: list[str]


def fit_baseline(
    features: pd.DataFrame, labels: pd.DataFrame, as_of: str, model_version: str = "0.1.0", feature_set: str = "baseline"
) -> TrainedModel:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    feature_columns = FEATURE_SETS[feature_set]
    training = features.merge(labels, on="customer_id", validate="one_to_one")
    if training["purchased_in_horizon"].nunique() < 2:
        raise ValueError("Training labels require both positive and negative examples")
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(training[feature_columns], training["purchased_in_horizon"])
    return TrainedModel(
        pipeline=pipeline, model_version=model_version, as_of=as_of, feature_set=feature_set, feature_columns=feature_columns
    )


def score(model: TrainedModel, features: pd.DataFrame) -> pd.DataFrame:
    result = features[["customer_id"]].copy()
    result["purchase_probability"] = model.pipeline.predict_proba(features[model.feature_columns])[:, 1]
    threshold = features["monetary_value"].quantile(0.75)
    result["segment_id"] = features["monetary_value"].ge(threshold).map(
        {True: "high_value", False: "developing"}
    )
    return result


def save(model: TrainedModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path) -> TrainedModel:
    return joblib.load(path)
