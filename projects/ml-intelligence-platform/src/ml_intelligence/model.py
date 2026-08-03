from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "frequency",
    "monetary_value",
    "average_order_value",
    "category_diversity",
    "days_since_last_purchase",
]


@dataclass
class TrainedModel:
    pipeline: Pipeline
    model_version: str
    as_of: str


def fit_baseline(features: pd.DataFrame, labels: pd.DataFrame, as_of: str, model_version: str = "0.1.0") -> TrainedModel:
    training = features.merge(labels, on="customer_id", validate="one_to_one")
    if training["purchased_in_horizon"].nunique() < 2:
        raise ValueError("Training labels require both positive and negative examples")
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(training[FEATURE_COLUMNS], training["purchased_in_horizon"])
    return TrainedModel(pipeline=pipeline, model_version=model_version, as_of=as_of)


def score(model: TrainedModel, features: pd.DataFrame) -> pd.DataFrame:
    result = features[["customer_id"]].copy()
    result["purchase_probability"] = model.pipeline.predict_proba(features[FEATURE_COLUMNS])[:, 1]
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
