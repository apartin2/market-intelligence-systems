from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .features import build_customer_features, build_purchase_labels
from .ingestion import load_olist_transactions, olist_quality_report
from .model import fit_baseline, save, score


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the reproducible propensity baseline.")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--transactions", help="Normalized transaction CSV (used by the fixture).")
    sources.add_argument("--olist-dir", help="Directory containing the required Olist CSV files.")
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--artifact-dir", default="artifacts")
    args = parser.parse_args()

    if args.olist_dir:
        transactions = load_olist_transactions(args.olist_dir)
        print(f"Olist quality report: {olist_quality_report(args.olist_dir)}")
    else:
        transactions = pd.read_csv(args.transactions)
    features = build_customer_features(transactions, args.as_of)
    labels = build_purchase_labels(transactions, args.as_of)
    model = fit_baseline(features, labels, args.as_of)
    artifact_dir = Path(args.artifact_dir)
    save(model, artifact_dir / "model.joblib")
    score(model, features).to_csv(artifact_dir / "scores.csv", index=False)
    print(f"Saved model and scores to {artifact_dir}")


if __name__ == "__main__":
    main()
