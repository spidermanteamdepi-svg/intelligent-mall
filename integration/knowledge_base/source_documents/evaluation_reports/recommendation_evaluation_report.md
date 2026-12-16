# Evaluation Report - Recommendation System

## Data
Simplified Instacart Market Basket Dataset (Kaggle: brendanartley/simplifiedinstacartdata).
3,346,083 orders, 206,209 customers, 49,685 products in baskets, 33.8M order-product rows.
No duplicates, no empty orders, no missing product info. Every customer has at least 3 orders.

## Protocol
- Split by time: each customer's last order (by timestamp) = test, all earlier orders = train.
- Metrics: Precision@10 and Recall@10 (average basket = 10 items, median = 8).
- Final evaluation on 20,000 random customers (seed 42).
- Hyperparameters tuned on 5,000 separate validation customers (no leakage into the final numbers).

## Results - full test basket (20,000 customers)
| Model | Precision@10 | Recall@10 |
|---|---|---|
| Popularity | 0.0721 | 0.0702 |
| User-Frequency (buy again) | 0.2648 | 0.3209 |
| Hybrid frequency + CF score (lambda=0, top-5000 items) | 0.2560 | 0.3002 |
| 10 again + 0 discover | 0.2650 | 0.3214 |
| 8 again + 2 discover (default) | 0.2388 | 0.2958 |
| 7 again + 3 discover | 0.2224 | 0.2795 |
| 5 again + 5 discover | 0.1845 | 0.2396 |
| 3 again + 7 discover | 0.1357 | 0.1832 |

Blending the CF score into the ranking did not help: on validation Precision@10 fell from 0.2593 (lambda=0)
to 0.1875 (lambda=1). Customers mostly repeat purchases, which User-Frequency already captures.

## Results - new items only (15,099 customers with at least one new item in the last order)
Items the customer bought before are excluded. Average new items per test basket: 4.18.
| Model | Precision@10 | Recall@10 |
|---|---|---|
| Popularity | 0.0225 | 0.0510 |
| Item-CF (cosine, alpha=0.5), full similarity | 0.0284 | 0.0676 |
| Item-CF, top-50 neighbors (deployed) | 0.0274 | 0.0649 |

Item-CF beats Popularity by about 26% (Precision) and 32% (Recall) on new items.
Validation tuning of alpha: 0.0294 (0.5), 0.0289 (0.65), 0.0281 (0.8), 0.0276 (1.0), 0.0235 (0.2), 0.0059 (0.0).

## Design decision
Buy-again items are far more likely to be bought (about 26% hit rate vs about 3% for new items), so each discover slot
costs accuracy. The default is 8 again + 2 discover, and `n_discover` is a parameter so the business can trade
accuracy for exploration.

## Verification
- predict.py reproduces the notebook results exactly on a 500-customer check (0.2454 / 0.2829 in both) and runs outside the notebook via CLI.
- New customer (empty history) returns popular items; invalid input returns status "error".

## Limitations
See README.md.
