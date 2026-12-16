"""Recommendation model - Intelligent Mall.

recommend(order_history, k=10, n_discover=2) -> dict (JSON-serializable)
  order_history: list of past orders, each order = list of product_ids
  Empty history (new customer) -> popular products.
CLI: python predict.py --input sample_input/user_1.json
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
from scipy import sparse

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
_state = {}


def _load():
    # Load the artifacts only once (lazy loading), then reuse them
    if not _state:
        _state["top_items"] = np.load(os.path.join(BASE, "top_items.npy"))
        _state["pop_prior"] = np.load(os.path.join(BASE, "pop_prior.npy"))
        _state["S"] = sparse.load_npz(os.path.join(BASE, "similarity.npz")).tocsr()
        with open(os.path.join(BASE, "product_names.json")) as f:
            _state["names"] = {int(k): v for k, v in json.load(f).items()}
        _state["index"] = {int(p): i for i, p in enumerate(_state["top_items"])}
    return _state


def recommend(order_history, k=10, n_discover=2):
    st = _load()
    top_items, S, pop_prior = st["top_items"], st["S"], st["pop_prior"]
    names, index = st["names"], st["index"]

    # Input validation: clear error messages instead of crashing
    if not isinstance(order_history, list) or any(not isinstance(o, list) for o in order_history):
        raise ValueError("order_history must be a list of orders, each order a list of product_ids")
    if not (isinstance(k, int) and k > 0):
        raise ValueError("k must be a positive integer")
    if not (isinstance(n_discover, int) and 0 <= n_discover <= k):
        raise ValueError("n_discover must be an integer between 0 and k")

    baskets = [sorted({int(p) for p in o}) for o in order_history if o]
    n_orders = len(baskets)

    if n_orders == 0:  # Cold start: new customer with no history -> popular items
        recs = [(int(p), float(pop_prior[i]), "popular") for i, p in enumerate(top_items[:k])]
    else:
        # "Buy again": the customer's most frequent products
        counts = Counter(p for b in baskets for p in b)
        ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        again = [(p, c / n_orders, "buy_again") for p, c in ranked[: k - n_discover]]

        # "Discover": new products similar to what the customer already buys
        seen_idx = [index[p] for p in counts if p in index]
        score = np.asarray(S[seen_idx].sum(axis=0)).ravel() if seen_idx else np.zeros(len(top_items))
        score = score + 1e-6 * pop_prior
        score[seen_idx] = -1.0  # never "discover" something already bought

        need = k - len(again)
        discover = []
        for j in np.argsort(-score)[:need]:
            if score[j] < 0:
                break
            discover.append((int(top_items[j]), float(score[j]), "discover"))
        recs = again + discover

    return {
        "model": "recommendation",
        "status": "success",
        "n_orders_used": n_orders,
        "k": k,
        "recommendations": [
            {"rank": i + 1, "product_id": p, "product_name": names.get(p, "unknown"),
             "type": t, "score": round(s, 4)}
            for i, (p, s, t) in enumerate(recs)
        ],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to input JSON")
    args = ap.parse_args()
    try:
        with open(args.input) as f:
            req = json.load(f)
        out = recommend(req.get("order_history", []), req.get("k", 10), req.get("n_discover", 2))
    except Exception as e:
        out = {"model": "recommendation", "status": "error", "message": str(e)}
    print(json.dumps(out, ensure_ascii=False, indent=2))
