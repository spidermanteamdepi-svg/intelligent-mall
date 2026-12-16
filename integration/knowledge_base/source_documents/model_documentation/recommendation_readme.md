# Recommendation System - Intelligent Mall

Item-based collaborative filtering + purchase-history model on the Simplified Instacart dataset.
For each customer it returns a mix of "buy again" items (from their own history)
and "discover" items (new items similar to what they buy).

## Folder
    Recommendation/
    |-- predict.py              # recommend() function + CLI
    |-- artifacts/              # similarity.npz, top_items.npy, pop_prior.npy, product_names.json, metadata.json
    |-- sample_input/           # user_1..3.json, new_customer.json, bad_input.json
    |-- sample_output.json
    |-- evaluation_report.md
    |-- requirements.txt

## Run
    pip install -r requirements.txt
    python predict.py --input sample_input/user_1.json

## Python call
    from predict import recommend
    result = recommend(order_history, k=10, n_discover=2)

## Input contract
    {
      "order_history": [[24852, 13176], [24852, 21137, 47209]],   # list of past orders, each = list of product_ids
      "k": 10,                                                     # optional, default 10
      "n_discover": 2                                              # optional, default 2 (0..k)
    }
- Empty `order_history` (new customer) returns popular products (`type: popular`).

## Output contract
    {
      "model": "recommendation",
      "status": "success",
      "n_orders_used": 5,
      "k": 10,
      "recommendations": [
        {"rank": 1, "product_id": 47788, "product_name": "Honeydew Melon", "type": "buy_again", "score": 1.0}
      ]
    }
- `type` is one of: `buy_again`, `discover`, `popular`.
- On invalid input: `{"model": "recommendation", "status": "error", "message": "..."}`.

## Notes for the Backend (suggested endpoint: POST /api/recommendations)
- The backend is responsible for supplying the customer's order history (list of lists of product_ids).
- `predict.py` loads the artifacts once (lazy) and is safe to import in FastAPI.
- Only the 5,000 most popular products can be recommended (see Limitations).

## Limitations
- Only the top 5,000 products (81.6% of train purchases) are modeled.
- Similarity matrix is truncated to the 50 nearest neighbors per item (about 0.001 Precision@10 loss on new items).
- Offline evaluation only; no online A/B test.
- 20,505 orders share a timestamp with another order of the same customer; ties broken by order_id.
- Product names only (no aisles/departments or reorder flag in this dataset version).
