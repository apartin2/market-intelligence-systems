from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluation import ranking_metrics
from .features import assert_complete_label_horizon, build_customer_features, build_purchase_labels
from .ingestion import load_olist_transactions
from .model import fit_baseline, score


def run_backtest(
    transactions: pd.DataFrame, train_as_of: str, test_as_of: str, horizon_days: int = 30, feature_set: str = "baseline"
) -> dict:
    train_cutoff = pd.Timestamp(train_as_of)
    test_cutoff = pd.Timestamp(test_as_of)
    if test_cutoff <= train_cutoff + pd.Timedelta(f"{horizon_days} days"):
        raise ValueError("test_as_of must be after the complete training label horizon")
    assert_complete_label_horizon(transactions, train_as_of, horizon_days)
    assert_complete_label_horizon(transactions, test_as_of, horizon_days)

    train_features = build_customer_features(transactions, train_as_of)
    train_labels = build_purchase_labels(transactions, train_as_of, horizon_days)
    model = fit_baseline(train_features, train_labels, train_as_of, feature_set=feature_set)
    test_features = build_customer_features(transactions, test_as_of)
    test_labels = build_purchase_labels(transactions, test_as_of, horizon_days)
    scored_labels = score(model, test_features).merge(test_labels, on="customer_id", validate="one_to_one")
    result = ranking_metrics(scored_labels)
    result.update({"train_as_of": train_as_of, "test_as_of": test_as_of, "horizon_days": horizon_days, "feature_set": feature_set})
    return result


def run_rolling_backtests(
    transactions: pd.DataFrame, folds: tuple[tuple[str, str], ...], horizon_days: int = 30, feature_set: str = "baseline"
) -> list[dict]:
    """Run predeclared forward-only train/test cutoff pairs."""
    return [
        run_backtest(transactions, train_as_of, test_as_of, horizon_days, feature_set)
        for train_as_of, test_as_of in folds
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a forward temporal propensity backtest.")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--transactions")
    sources.add_argument("--olist-dir")
    parser.add_argument("--train-as-of", required=True)
    parser.add_argument("--test-as-of", required=True)
    parser.add_argument(
        "--fold",
        action="append",
        help="Additional forward fold as TRAIN_AS_OF|TEST_AS_OF; may be repeated.",
    )
    parser.add_argument("--output", default="artifacts/backtest.json")
    parser.add_argument("--feature-set", choices=["baseline", "behavioral"], default="baseline")
    args = parser.parse_args()
    transactions = load_olist_transactions(args.olist_dir) if args.olist_dir else pd.read_csv(args.transactions)
    folds = [(args.train_as_of, args.test_as_of)]
    for fold in args.fold or []:
        try:
            train_as_of, test_as_of = fold.split("|", maxsplit=1)
        except ValueError as error:
            raise ValueError("Each --fold must be TRAIN_AS_OF|TEST_AS_OF") from error
        folds.append((train_as_of, test_as_of))
    results = run_rolling_backtests(transactions, tuple(folds), feature_set=args.feature_set)
    result = results[0] if len(results) == 1 else {"folds": results}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
