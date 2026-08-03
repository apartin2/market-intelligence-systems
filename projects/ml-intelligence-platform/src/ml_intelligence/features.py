from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = {"customer_id", "transaction_id", "timestamp", "quantity", "price", "category"}


def build_customer_features(transactions: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """Aggregate only information that existed strictly before ``as_of``."""
    missing = REQUIRED_COLUMNS - set(transactions.columns)
    if missing:
        raise ValueError(f"Transactions missing required columns: {sorted(missing)}")

    cutoff = pd.Timestamp(as_of)
    frame = transactions.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    history = frame.loc[frame["timestamp"] < cutoff].copy()
    if history.empty:
        raise ValueError("No transactions exist before as_of")
    history["revenue"] = history["quantity"] * history["price"]
    order_totals = history.groupby(["customer_id", "transaction_id"], as_index=False).agg(
        order_value=("revenue", "sum"), order_timestamp=("timestamp", "max")
    )
    customer_orders = order_totals.groupby("customer_id", as_index=False).agg(
        frequency=("transaction_id", "nunique"),
        monetary_value=("order_value", "sum"),
        average_order_value=("order_value", "mean"),
        last_purchase=("order_timestamp", "max"),
    )
    category_diversity = history.groupby("customer_id", as_index=False).agg(category_diversity=("category", "nunique"))
    grouped = customer_orders.merge(category_diversity, on="customer_id", validate="one_to_one")
    grouped["days_since_last_purchase"] = (cutoff - grouped.pop("last_purchase")).dt.days
    first_purchase = order_totals.groupby("customer_id", as_index=False).agg(first_purchase=("order_timestamp", "min"))
    grouped = grouped.merge(first_purchase, on="customer_id", validate="one_to_one")
    grouped["customer_tenure_days"] = (cutoff - grouped.pop("first_purchase")).dt.days

    recent = order_totals.loc[order_totals["order_timestamp"] >= cutoff - pd.Timedelta("30 days")]
    trailing = order_totals.loc[order_totals["order_timestamp"] >= cutoff - pd.Timedelta("90 days")]
    recent_metrics = recent.groupby("customer_id", as_index=False).agg(
        orders_last_30d=("transaction_id", "nunique"), spend_last_30d=("order_value", "sum")
    )
    trailing_metrics = trailing.groupby("customer_id", as_index=False).agg(
        orders_last_90d=("transaction_id", "nunique"), spend_last_90d=("order_value", "sum")
    )
    category_revenue = history.groupby(["customer_id", "category"], as_index=False).agg(category_revenue=("revenue", "sum"))
    category_revenue["share"] = category_revenue["category_revenue"] / category_revenue.groupby("customer_id")["category_revenue"].transform("sum")
    concentration = category_revenue.assign(squared_share=lambda value: value["share"] ** 2).groupby(
        "customer_id", as_index=False
    ).agg(category_spend_concentration=("squared_share", "sum"))
    grouped = grouped.merge(recent_metrics, on="customer_id", how="left")
    grouped = grouped.merge(trailing_metrics, on="customer_id", how="left")
    grouped = grouped.merge(concentration, on="customer_id", how="left")
    grouped[["orders_last_30d", "spend_last_30d", "orders_last_90d", "spend_last_90d"]] = grouped[
        ["orders_last_30d", "spend_last_30d", "orders_last_90d", "spend_last_90d"]
    ].fillna(0)
    grouped["recent_spend_share_90d"] = grouped["spend_last_30d"] / grouped["spend_last_90d"].where(
        grouped["spend_last_90d"].ne(0), 1
    )
    return grouped.sort_values("customer_id").reset_index(drop=True)


def build_purchase_labels(transactions: pd.DataFrame, as_of: str, horizon_days: int = 30) -> pd.DataFrame:
    """Return the post-cutoff purchase target for customers observed before the cutoff."""
    cutoff = pd.Timestamp(as_of)
    frame = transactions.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    observed = set(frame.loc[frame["timestamp"] < cutoff, "customer_id"])
    horizon_end = cutoff + pd.Timedelta(f"{int(horizon_days)} days")
    purchasers = set(frame.loc[(frame["timestamp"] >= cutoff) & (frame["timestamp"] < horizon_end), "customer_id"])
    return pd.DataFrame({"customer_id": sorted(observed)}).assign(
        purchased_in_horizon=lambda value: value["customer_id"].isin(purchasers).astype(int)
    )


def assert_complete_label_horizon(transactions: pd.DataFrame, as_of: str, horizon_days: int = 30) -> None:
    """Reject a cutoff whose future outcome window is not fully observable."""
    frame = transactions.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    required_end = pd.Timestamp(as_of) + pd.Timedelta(f"{int(horizon_days)} days")
    observed_end = frame["timestamp"].max()
    if observed_end < required_end:
        raise ValueError(
            f"Incomplete label horizon: need observations through {required_end.isoformat()}, "
            f"but source ends at {observed_end.isoformat()}"
        )
