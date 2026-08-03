from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .features import build_customer_features, build_purchase_labels
from .model import fit_baseline, save, score


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the reproducible propensity baseline.")
    parser.add_argument("--transactions", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--artifact-dir", default="artifacts")
    args = parser.parse_args()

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
