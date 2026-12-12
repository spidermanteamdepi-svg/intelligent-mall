import argparse
import json
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "yelp_distilbert" 
MAX_LEN = 256


class SentimentModel:
    def __init__(self, model_path=DEFAULT_MODEL, low=0.4, high=0.6, batch_size=32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = (AutoModelForSequenceClassification
                      .from_pretrained(model_path).to(self.device).eval())
        self.model_path, self.low, self.high, self.bs = model_path, low, high, batch_size

    @torch.no_grad()
    def predict_proba(self, texts):
    
        probs = []
        for i in range(0, len(texts), self.bs):
            enc = self.tok(texts[i:i + self.bs], truncation=True, max_length=MAX_LEN,
                           padding=True, return_tensors="pt").to(self.device)
            p = torch.softmax(self.model(**enc).logits, dim=-1)[:, 1]
            probs.extend(p.cpu().tolist())
        return np.array(probs)

    def label(self, p):
        if p < self.low:
            return "negative"
        if p > self.high:
            return "positive"
        return "neutral"


def recommend(score):
    if score >= 0.75:
        return {"level": "excellent", "recommendation": "Highly recommended - promote this store."}
    if score >= 0.55:
        return {"level": "good", "recommendation": "Recommended - minor improvements possible."}
    if score >= 0.40:
        return {"level": "mixed", "recommendation": "Mixed feedback - review customer complaints."}
    return {"level": "poor", "recommendation": "Needs attention - investigate service/quality issues."}


def analyze(reviews, stores=None, model=None, model_path=DEFAULT_MODEL, low=0.4, high=0.6):
    reviews = [str(r) for r in reviews]
    model = model or SentimentModel(model_path, low, high)
    probs = model.predict_proba(reviews)

    predictions = []
    for i, (text, p) in enumerate(zip(reviews, probs)):
        item = {"review": text, "p_positive": round(float(p), 4), "sentiment": model.label(p)}
        if stores is not None:
            item["store"] = str(stores[i])
        predictions.append(item)

    df = pd.DataFrame(predictions)
    result = {
        "model": model.model_path,
        "neutral_zone": [model.low, model.high],
        "summary": {
            "total": len(df),
            "positive": int((df["sentiment"] == "positive").sum()),
            "neutral": int((df["sentiment"] == "neutral").sum()),
            "negative": int((df["sentiment"] == "negative").sum()),
            "average_p_positive": round(float(df["p_positive"].mean()), 4),
        },
        "predictions": predictions,
    }

    if stores is not None:
        g = df.groupby("store")["p_positive"].agg(score="mean", reviews="count")
        g = g.sort_values("score", ascending=False)
        result["stores"] = [
            {"store": name, "score": round(float(row.score), 4),
             "reviews": int(row.reviews), **recommend(row.score)}
            for name, row in g.iterrows()
        ]
    return result


def main():
    ap = argparse.ArgumentParser(description="Smart Mall sentiment analysis -> JSON")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", nargs="+", help="one or more reviews")
    src.add_argument("--input", help="CSV file with 'review' (and optional 'store') column")
    ap.add_argument("--output", help="write JSON to this file instead of printing")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model folder or HF Hub id")
    ap.add_argument("--low", type=float, default=0.4)
    ap.add_argument("--high", type=float, default=0.6)
    args = ap.parse_args()

    stores = None
    if args.text:
        reviews = args.text
    else:
        df = pd.read_csv(args.input)
        if "review" not in df.columns:
            sys.exit("Error: the CSV must contain a 'review' column.")
        df = df.dropna(subset=["review"])
        reviews = df["review"].tolist()
        if "store" in df.columns:
            stores = df["store"].tolist()

    result = analyze(reviews, stores, model_path=args.model, low=args.low, high=args.high)
    out = json.dumps(result, ensure_ascii=False, indent=2)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(out)
        print(f"Saved -> {args.output}")
    else:
        print(out)


if __name__ == "__main__":
    main()
