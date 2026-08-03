from pathlib import Path

import pytest

from ml_intelligence.ingestion import load_olist_transactions, olist_quality_report
from ml_intelligence.features import build_customer_features


OLIST_FIXTURE = Path(__file__).parent / "fixtures" / "olist"


def test_olist_ingestion_uses_customer_unique_id_and_filters_non_delivered_orders() -> None:
    transactions = load_olist_transactions(OLIST_FIXTURE)
    assert transactions["customer_id"].tolist() == ["u1", "u1", "u2"]
    assert transactions["transaction_id"].tolist() == ["o1", "o1", "o2"]
    assert transactions["price"].tolist() == [115.0, 25.0, 60.0]
    assert transactions["category"].tolist() == ["computers", "books", "unknown"]


def test_olist_quality_report_makes_eligibility_visible() -> None:
    assert olist_quality_report(OLIST_FIXTURE) == {
        "source_orders": 3,
        "delivered_orders": 2,
        "eligible_order_lines": 3,
        "unique_customers": 2,
        "missing_category_lines": 1,
    }


def test_order_value_is_aggregated_before_average_order_value() -> None:
    features = build_customer_features(load_olist_transactions(OLIST_FIXTURE), "2017-10-01T00:00:00Z")
    customer = features.loc[features.customer_id == "u1"].iloc[0]
    assert customer.frequency == 1
    assert customer.monetary_value == 140.0
    assert customer.average_order_value == 140.0
    assert customer.orders_last_30d == 1
    assert customer.category_spend_concentration == pytest.approx(0.706633)
