from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluation import ranking_metrics
from .features import build_customer_features, build_purchase_labels
from .ingestion import load_olist_transactions
from .model import fit_baseline, score


def run_backtest(transactions: pd.DataFrame, train_as_of: str, test_as_of: str, horizon_days: int = 30) -> dict:
    train_cutoff = pd.Timestamp(train_as_of)
    test_cutoff = pd.Timestamp(test_as_of)
    if test_cutoff <= train_cutoff + pd.Timedelta(f"{horizon_days} days"):
        raise ValueError("test_as_of must be after the complete training label horizon")

    train_features = build_customer_features(transactions, train_as_of)
    train_labels = build_purchase_labels(transactions, train_as_of, horizon_days)
    model = fit_baseline(train_features, train_labels, train_as_of)
    test_features = build_customer_features(transactions, test_as_of)
    test_labels = build_purchase_labels(transactions, test_as_of, horizon_days)
    scored_labels = score(model, test_features).merge(test_labels, on="customer_id", validate="one_to_one")
    result = ranking_metrics(scored_labels)
    result.update({"train_as_of": train_as_of, "test_as_of": test_as_of, "horizon_days": horizon_days})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a forward temporal propensity backtest.")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--transactions")
    sources.add_argument("--olist-dir")
    parser.add_argument("--train-as-of", required=True)
    parser.add_argument("--test-as-of", required=True)
    parser.add_argument("--output", default="artifacts/backtest.json")
    args = parser.parse_args()
    transactions = load_olist_transactions(args.olist_dir) if args.olist_dir else pd.read_csv(args.transactions)
    result = run_backtest(transactions, args.train_as_of, args.test_as_of)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
