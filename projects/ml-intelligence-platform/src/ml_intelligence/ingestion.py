from __future__ import annotations

from pathlib import Path

import pandas as pd


OLIST_FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
}


def load_olist_transactions(data_dir: str | Path) -> pd.DataFrame:
    """Normalize Olist's relational tables to the model transaction contract."""
    directory = Path(data_dir)
    paths = {name: directory / filename for name, filename in OLIST_FILES.items()}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required Olist files: {missing}")

    orders = pd.read_csv(paths["orders"])
    items = pd.read_csv(paths["items"])
    customers = pd.read_csv(paths["customers"])
    products = pd.read_csv(paths["products"])

    orders = orders.loc[
        orders["order_status"].eq("delivered") & orders["order_purchase_timestamp"].notna(),
        ["order_id", "customer_id", "order_purchase_timestamp"],
    ]
    customers = customers[["customer_id", "customer_unique_id"]]
    items = items[["order_id", "order_item_id", "product_id", "price", "freight_value"]]
    products = products[["product_id", "product_category_name"]]

    frame = orders.merge(customers, on="customer_id", how="inner", validate="many_to_one")
    frame = frame.merge(items, on="order_id", how="inner", validate="one_to_many")
    frame = frame.merge(products, on="product_id", how="left", validate="many_to_one")
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce") + pd.to_numeric(frame["freight_value"], errors="coerce")
    frame = frame.loc[frame["price"].notna() & frame["price"].ge(0)].copy()
    frame["category"] = frame["product_category_name"].fillna("unknown")
    frame["timestamp"] = pd.to_datetime(frame["order_purchase_timestamp"], utc=True, errors="coerce")
    frame = frame.loc[frame["timestamp"].notna()]
    normalized = pd.DataFrame(
        {
            "customer_id": frame["customer_unique_id"],
            "transaction_id": frame["order_id"],
            "timestamp": frame["timestamp"],
            "quantity": 1,
            "price": frame["price"],
            "category": frame["category"],
        }
    )
    return normalized.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)


def olist_quality_report(data_dir: str | Path) -> dict[str, int]:
    """Return compact source and eligibility counts for an ingestion run."""
    directory = Path(data_dir)
    orders = pd.read_csv(directory / OLIST_FILES["orders"])
    transactions = load_olist_transactions(directory)
    return {
        "source_orders": len(orders),
        "delivered_orders": int(orders["order_status"].eq("delivered").sum()),
        "eligible_order_lines": len(transactions),
        "unique_customers": int(transactions["customer_id"].nunique()),
        "missing_category_lines": int(transactions["category"].eq("unknown").sum()),
    }
