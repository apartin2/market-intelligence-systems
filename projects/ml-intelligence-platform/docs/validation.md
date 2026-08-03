# Temporal validation and leakage controls

## Prediction contract

The propensity score is made at the decision cutoff (`as_of`). A feature may use only data timestamped strictly before that cutoff. The label is whether the customer places an order in the following 30 days, including the cutoff and excluding the horizon end.

## Controls implemented

| Risk | Control |
| --- | --- |
| Future transaction leakage | Feature construction filters timestamps `< as_of`; a regression test mutates a future transaction and requires identical features. |
| Incomplete outcome window | Backtests reject a cutoff unless source observations extend through the full 30-day label horizon. |
| Random-split optimism | Evaluation trains at an earlier cutoff and scores a later cutoff only. |
| Grain mismatch | Order value is aggregated across line items before computing average order value. |
| Sparse-event overstatement | Reports Precision@K, Recall@K, lift@K, PR-AUC, and a Wilson 95% interval for Precision@K. |

## Feature availability

The current features are behavioral aggregates from prior completed purchases: order frequency, total monetary value, order-level average value, category diversity, and days since last purchase. They are safe only under the stated assumption that historical orders and their freight amounts are available at scoring time.

Do not add delivery outcome, review, payment approval, estimated delivery, or other post-purchase fields to this propensity model without a separate availability review. Those fields are potential target leakage.

## Next statistical step

Run the same forward backtest over multiple rolling cutoffs. Report the distribution of Precision@K and lift, not only a single favorable split. Any model comparison must use the same cutoffs, outreach budgets, and feature-availability contract.
