from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .backtest import run_rolling_backtests
from .ingestion import load_olist_transactions


def summarize(folds: list[dict]) -> dict:
    result = {"folds": len(folds), "mean_pr_auc": round(sum(fold["pr_auc"] for fold in folds) / len(folds), 6)}
    for budget in ("1pct", "5pct", "10pct"):
        result[budget] = {
            metric: round(sum(fold["ranking"][budget][metric] for fold in folds) / len(folds), 6)
            for metric in ("precision_at_k", "recall_at_k", "lift_at_k")
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare leak-safe feature sets on fixed forward folds.")
    parser.add_argument("--olist-dir", required=True)
    parser.add_argument("--output", default="artifacts/ablation.json")
    args = parser.parse_args()
    transactions = load_olist_transactions(args.olist_dir)
    folds = (
        ("2017-10-01T00:00:00Z", "2018-01-01T00:00:00Z"),
        ("2018-01-01T00:00:00Z", "2018-04-01T00:00:00Z"),
        ("2018-04-01T00:00:00Z", "2018-07-01T00:00:00Z"),
    )
    result = {}
    for feature_set in ("baseline", "behavioral"):
        outcomes = run_rolling_backtests(transactions, folds, feature_set=feature_set)
        result[feature_set] = {"summary": summarize(outcomes), "folds": outcomes}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: value["summary"] for name, value in result.items()}, indent=2))


if __name__ == "__main__":
    main()
