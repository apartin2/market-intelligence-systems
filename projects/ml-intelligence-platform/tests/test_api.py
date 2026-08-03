from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from ml_intelligence.api import create_app
from ml_intelligence.features import build_customer_features, build_purchase_labels
from ml_intelligence.model import fit_baseline, save, score


def test_decision_endpoint_returns_contract(tmp_path: Path) -> None:
    transactions = pd.read_csv(Path(__file__).parent / "fixtures" / "transactions.csv")
    as_of = "2024-02-01T00:00:00Z"
    features = build_customer_features(transactions, as_of)
    model = fit_baseline(features, build_purchase_labels(transactions, as_of), as_of)
    save(model, tmp_path / "model.joblib")
    score(model, features).to_csv(tmp_path / "scores.csv", index=False)

    response = TestClient(create_app(tmp_path)).get("/v1/segments/high_value/decision")

    assert response.status_code == 200
    body = response.json()
    assert body["segment_id"] == "high_value"
    assert body["model_version"] == "0.1.0"
    assert 1 <= body["population"] < 8


def test_unknown_segment_returns_not_found(tmp_path: Path) -> None:
    transactions = pd.read_csv(Path(__file__).parent / "fixtures" / "transactions.csv")
    as_of = "2024-02-01T00:00:00Z"
    features = build_customer_features(transactions, as_of)
    model = fit_baseline(features, build_purchase_labels(transactions, as_of), as_of)
    save(model, tmp_path / "model.joblib")
    score(model, features).to_csv(tmp_path / "scores.csv", index=False)

    response = TestClient(create_app(tmp_path)).get("/v1/segments/not_a_segment/decision")

    assert response.status_code == 404
