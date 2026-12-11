# ML Intelligence Platform

A small, reproducible reference system for customer propensity modeling and decision intelligence. It demonstrates the mechanics that often get hidden in notebook-only work: time-aware feature construction, a forward-looking target, persisted model artifacts, and a typed inference API.

The included CSV is synthetic and deliberately small. It lets reviewers run the entire workflow offline. The production-shaped path uses the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), a multi-table marketplace dataset with orders, customers, line items, payments, products, reviews, sellers, and geolocation.

## What it does

1. Normalizes Olist's order, customer, item, and product tables into a model transaction contract.
2. Builds customer features only from transactions before an `as_of` timestamp.
3. Labels each customer by whether they purchase in the following 30 days.
4. Fits a logistic-regression baseline.
5. Assigns a transparent value segment (`high_value` or `developing`) from the score input and serves a segment-level priority decision with model version and reason codes.

This is a reference baseline, not a claim of production performance. The synthetic fixture exists for reproducibility, not model-quality reporting.

The primary model is intentionally a rare-event propensity problem. Its business value is assessed as a ranked outreach list, using Precision@K, Recall@K, lift@K, and PR-AUC—not accuracy or ROC-AUC alone.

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

## Olist data path

Download the public Olist dataset to `data/raw/olist` using the free Kaggle CLI or the dataset's download button. Kaggle may require a free account/API token; do not commit that token. The data directory should contain at least:

```text
olist_orders_dataset.csv
olist_order_items_dataset.csv
olist_customers_dataset.csv
olist_products_dataset.csv
```

Train against the relational source with:

```bash
.venv\Scripts\python -m ml_intelligence.train \
  --olist-dir data/raw/olist \
  --as-of 2017-10-01T00:00:00Z \
  --artifact-dir artifacts
```

The ingestion step filters to delivered orders, uses `customer_unique_id` rather than order-specific customer IDs, includes freight in line value, maps missing product categories to `unknown`, and emits a source-quality report. See [Olist data notes](docs/olist-data.md) for grain and modeling boundaries.

## Temporal backtest

Evaluate the outreach ranking on a later, untouched decision date:

```bash
.venv\Scripts\python -m ml_intelligence.backtest \
  --olist-dir data/raw/olist \
  --train-as-of 2017-10-01T00:00:00Z \
  --test-as-of 2018-01-01T00:00:00Z \
  --fold "2018-01-01T00:00:00Z|2018-04-01T00:00:00Z" \
  --fold "2018-04-01T00:00:00Z|2018-07-01T00:00:00Z" \
  --output artifacts/olist-backtest.json
```

The backtest requires every test cutoff to follow its complete 30-day training-label horizon. It reports the baseline event rate alongside precision, recall, and lift at 1%, 5%, and 10% outreach budgets. Use predeclared `--fold` pairs to compare performance across multiple forward decision dates.

See [temporal validation and leakage controls](docs/validation.md) for the prediction-time data contract, tested controls, and feature-availability rules.

## Feature ablation

Compare the RFM-style baseline with a predeclared behavioral set (trailing 30/90-day activity, tenure, category-spend concentration, and recent-spend share) using the fixed rolling folds:

```bash
.venv\Scripts\python -m ml_intelligence.ablation \
  --olist-dir data/raw/olist \
  --output artifacts/olist-ablation.json
```

The behavioral set is evaluated only through pre-cutoff data and is not selected on a single backtest split.

## Observed Olist Benchmark Results

Normalized Olist dataset: **110,197 order-item rows**, **93,358 unique customers** (`delivered` orders, `customer_unique_id`).

### 1. Rolling 30-day repeat-purchase backtest (`behavioral` features, LogisticRegression baseline)

| Train `as_of` → Test `as_of` | Population | Positives (base rate) | PR-AUC | Lift@1% | Lift@5% |
|---|---:|---:|---:|---:|---:|
| `2017-10-01` → `2018-01-01` | 42,395 | 132 (0.31%) | 0.0232 | 7.57x | 3.18x |
| `2018-01-01` → `2018-04-01` | 62,299 | 162 (0.26%) | 0.0090 | 6.17x | 3.46x |
| `2018-04-01` → `2018-07-01` | 81,265 | 145 (0.18%) | 0.0105 | 4.83x | 3.03x |

### 2. Calibration & Expected-Value Policy (`V = $120`, `C = $0.50`, breakeven `p >= 0.0042`)

| Fold | Model | PR-AUC | Lift@1% | 10-bin ECE | Contacted | Predicted EV | Realized EV |
|---|---|---:|---:|---:|---:|---:|---:|
| `2017-10` → `2018-01` | `logreg_baseline` | 0.0232 | 7.57x | 0.000176 | 6,076 | \$3,043.70 | **\$562.00** |
| `2017-10` → `2018-01` | `gbdt_raw` | 0.0082 | 7.57x | 0.000198 | 6,382 | \$2,571.57 | **-\$71.00** |
| `2017-10` → `2018-01` | `gbdt_sigmoid` | 0.0101 | 5.30x | 0.000144 | 2,878 | \$443.99 | **\$721.00** |
| `2017-10` → `2018-01` | `gbdt_isotonic` | 0.0081 | 6.82x | 0.000043 | 3,952 | \$1,187.62 | **\$544.00** |
| `2018-01` → `2018-04` | `logreg_baseline` | 0.0090 | 6.17x | 0.000616 | 1,860 | \$2,635.35 | **\$1,830.00** |
| `2018-01` → `2018-04` | `gbdt_raw` | 0.0030 | 2.47x | 0.000640 | 3,019 | \$2,159.78 | **\$170.50** |
| `2018-01` → `2018-04` | `gbdt_sigmoid` | 0.0049 | 4.94x | 0.000567 | 3,034 | \$1,213.75 | **\$1,003.00** |
| `2018-01` → `2018-04` | `gbdt_isotonic` | 0.0046 | 5.56x | 0.000627 | 5,032 | \$2,404.11 | **\$964.00** |

**Key findings:** (1) On this ultra-rare-event (`0.2%–0.3%`) tabular split, the simpler `logreg_baseline` outperforms uncalibrated GBDT on PR-AUC and Fold-2 EV; (2) `gbdt_raw` over-predicts tail probabilities on Fold 1 (`+$2,572` predicted vs `-$71` realized), while Platt/isotonic calibration restores positive realized EV (`+$544–$721`).

### 3. Kaplan-Meier interpurchase survival (`as_of 2018-01-01`, 43,695 durations, 1,300 repeat events)
`t<=7d`: `S(t)=0.9856` · `t<=30d`: `S(t)=0.9805` · `t<=90d`: `S(t)=0.9731` · `t<=180d`: `S(t)=0.9659`

## Next Olist use case

Delivery-risk intervention is a planned second pillar, not a replacement for propensity. It will predict late-delivery risk at order approval and recommend proactive outreach or escalation. This introduces a distinct operational label while reusing the same source-quality and temporal-validation discipline.

## Validation boundary

The feature builder rejects a transaction at or after `as_of`. The training target looks ahead only after that boundary. This is the minimum control needed to prevent obvious temporal leakage; a real dataset should add multiple rolling cutoffs and a final untouched test window.

## Public data

Use `python -m ml_intelligence.download --url <public-dataset-url> --output data/raw/source.zip` to retrieve an openly licensed source and write a provenance record. Confirm the source's license and access requirements before use. Olist's canonical distribution is on Kaggle; its access terms take precedence over any third-party mirror.
