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

    grouped = history.groupby("customer_id", as_index=False).agg(
        frequency=("transaction_id", "nunique"),
        monetary_value=("revenue", "sum"),
        average_order_value=("revenue", "mean"),
        category_diversity=("category", "nunique"),
        last_purchase=("timestamp", "max"),
    )
    grouped["days_since_last_purchase"] = (cutoff - grouped.pop("last_purchase")).dt.days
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
