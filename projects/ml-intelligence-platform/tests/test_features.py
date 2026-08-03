from pathlib import Path

import pandas as pd

from ml_intelligence.features import build_customer_features, build_purchase_labels


FIXTURE = Path(__file__).parent / "fixtures" / "transactions.csv"
AS_OF = "2024-02-01T00:00:00Z"


def test_features_exclude_future_transactions() -> None:
    transactions = pd.read_csv(FIXTURE)
    features = build_customer_features(transactions, AS_OF)
    c01 = features.loc[features.customer_id == "c01"].iloc[0]
    assert c01.frequency == 2
    assert c01.monetary_value == 200


def test_labels_are_formed_after_cutoff() -> None:
    labels = build_purchase_labels(pd.read_csv(FIXTURE), AS_OF)
    assert labels.loc[labels.customer_id == "c01", "purchased_in_horizon"].item() == 1
    assert labels.loc[labels.customer_id == "c02", "purchased_in_horizon"].item() == 0
