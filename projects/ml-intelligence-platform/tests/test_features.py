from pathlib import Path

import pandas as pd

from ml_intelligence.features import assert_complete_label_horizon, build_customer_features, build_purchase_labels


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


def test_features_do_not_change_when_future_transactions_change() -> None:
    transactions = pd.read_csv(FIXTURE)
    changed = transactions.copy()
    changed.loc[changed.transaction_id == "t12", "price"] = 999999
    pd.testing.assert_frame_equal(
        build_customer_features(transactions, AS_OF), build_customer_features(changed, AS_OF)
    )


def test_incomplete_label_horizon_is_rejected() -> None:
    with __import__("pytest").raises(ValueError, match="Incomplete label horizon"):
        assert_complete_label_horizon(pd.read_csv(FIXTURE), "2024-02-01T00:00:00Z")
