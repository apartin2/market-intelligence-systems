# Olist data notes

## Source and access

The real-data workflow uses the public [Brazilian E-Commerce dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). The repository does not redistribute its files. Download the source yourself, review the Kaggle dataset terms, and retain the source URL and retrieval date in any experiment record.

## Modeling grain

Olist's `customer_id` identifies the customer record associated with one order; it is not appropriate for repeat-purchase features. The ingestion layer joins it to `customer_unique_id`, then emits one normalized row per order item:

| Normalized field | Olist source |
| --- | --- |
| `customer_id` | `customers.customer_unique_id` |
| `transaction_id` | `orders.order_id` |
| `timestamp` | `orders.order_purchase_timestamp` |
| `quantity` | constant `1` per order-item row |
| `price` | `items.price + items.freight_value` |
| `category` | `products.product_category_name`, or `unknown` |

Only delivered orders with a purchase timestamp and a non-negative line value enter the baseline. The raw source is retained separately so dropped records can be investigated rather than silently repaired.

## Important limitations

- The source ends in 2018; it is appropriate for reproducible historical modeling, not current market inference.
- Olist is an observational marketplace dataset. Propensity is predictive, not causal uplift.
- A 30-day purchase label is intentionally simple. Later milestones should test rolling cutoffs, category-specific horizons, calibration stability, and customer eligibility rules.
- Repeat purchase is a rare event in this source. The primary decision metric is therefore precision and recall at a constrained outreach budget, with lift over the observed base rate; accuracy is not meaningful.
