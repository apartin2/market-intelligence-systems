# ML Intelligence Platform

A small, reproducible reference system for customer propensity modeling and decision intelligence. It demonstrates the mechanics that often get hidden in notebook-only work: time-aware feature construction, a forward-looking target, persisted model artifacts, and a typed inference API.

The included CSV is synthetic and deliberately small. It lets reviewers run the entire workflow offline. A public-data downloader is included for experimentation, but data is never downloaded automatically during tests or application startup.

## What it does

1. Builds customer features only from transactions before an `as_of` timestamp.
2. Labels each customer by whether they purchase in the following 30 days.
3. Fits a logistic-regression baseline.
4. Assigns a transparent value segment (`high_value` or `developing`) from the score input and serves a segment-level priority decision with model version and reason codes.

This is a reference baseline, not a claim of production performance. The synthetic fixture exists for reproducibility, not model-quality reporting.

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m ml_intelligence.train \
  --transactions tests/fixtures/transactions.csv \
  --as-of 2024-02-01T00:00:00Z \
  --artifact-dir artifacts
.venv\Scripts\uvicorn ml_intelligence.api:app --factory --port 8000
```

Then open `http://127.0.0.1:8000/docs` or call:

```bash
curl http://127.0.0.1:8000/v1/segments/high_value/decision
```

## Validation boundary

The feature builder rejects a transaction at or after `as_of`. The training target looks ahead only after that boundary. This is the minimum control needed to prevent obvious temporal leakage; a real dataset should add multiple rolling cutoffs and a final untouched test window.

## Public data

Use `python -m ml_intelligence.download --url <public-dataset-url> --output data/raw/source.zip` to retrieve an openly licensed source. The command uses only Python's standard library, makes no authenticated requests, and writes a provenance record beside the download. Confirm the dataset license and schema before using it.
