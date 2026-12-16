"""Verified evaluation evidence and model cards for the project models.

The values below are transcribed from the cited project reports. Where a
machine-readable report exists, it is loaded at request time so the dashboard
reflects the checked artifact rather than a hand-entered duplicate.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODEL_CARDS = [
    {"key":"fire_smoke","name":"Fire & Smoke Detection","task_type":"Image classification","description":"Classifies an indoor image as fire, smoke, or safe.","input":"One JPG, PNG, or WEBP image.","output":"Predicted class, confidence, and class probabilities.","version":"1","limitations":"Indoor benchmark only. It is not a certified fire alarm and its output requires human confirmation.","source":"integration/EVALUATION.md; deployment model/deployment model/output"},
    {"key":"smart_parking","name":"Smart Parking","task_type":"Image classification","description":"Classifies one pre-cropped parking stall as Free or Busy.","input":"One parking-stall crop; full-frame stall detection is not supported.","output":"Free/Busy class, confidence, and availability flag.","version":"V2","limitations":"PKLot benchmark only. It does not find stalls in a full camera image; false Busy errors remain concentrated on two recording dates.","source":"smart/Smart_Parking/outputs/v2/full_test_evaluation.json"},
    {"key":"sales_prediction","name":"Sales Prediction","task_type":"Regression / forecasting","description":"Forecasts daily sales from the bundled historical retail series.","input":"Forecast horizon and optional historical cutoff date.","output":"A dated list of predicted sales values.","version":"1","limitations":"UK Online Retail II data from 2009–2011; not mall point-of-sale data.","source":"integration/EVALUATION.md"},
    {"key":"crowd_prediction","name":"Crowd Prediction","task_type":"Regression / forecasting","description":"Estimates pedestrian counts for a street station and time.","input":"Date, hour, station, and optional weather and incident fields.","output":"Predicted pedestrians per hour.","version":"1","limitations":"Würzburg street-counter proxy; not mall visitor counts.","source":"Crowd/Crowd/artifacts/evaluation_metrics.json"},
    {"key":"recommendation","name":"Recommendation System","task_type":"Recommendation / ranking","description":"Ranks repeat-purchase and discovery items from an order history.","input":"A list of product-ID baskets, requested ranking length, and discovery count.","output":"Ranked product IDs, names, types, and scores.","version":"1","limitations":"Offline Instacart benchmark and catalog; no mall catalog or online A/B evidence.","source":"Recommendation_Final (1)/Recommendation/evaluation_report.md"},
    {"key":"waste_detection","name":"Waste Management","task_type":"Object detection","description":"Detects generic waste objects in an image.","input":"One image and an optional confidence threshold.","output":"Detected object classes, scores, and bounding boxes.","version":"1","limitations":"One generic waste class; no bin identity, fill level, or pickup estimate.","source":"integration/waste_evaluation.json"},
    {"key":"customer_sentiment","name":"Customer Sentiment Analysis","task_type":"Text classification","description":"Scores customer review text for negative or positive sentiment. A configurable probability band labels uncertain scores as neutral.","input":"One to 100 customer review texts; optional store labels.","output":"Positive probability and negative/neutral/positive label per review, plus aggregate counts and optional per-store average.","version":"DistilBERT checkpoint 17,500","limitations":"The model head is trained as binary negative/positive classification; neutral is a post-processing threshold, not a trained class. Bundled Trainer logs show validation metrics only; dataset provenance, split details, sample count, and an independent test report are absent.","source":"yelp_distilbert/checkpoint-17500/trainer_state.json"},
]

def _read_json(relative_path: str) -> dict:
    with (ROOT / relative_path).open("r", encoding="utf-8") as stream:
        return json.load(stream)

def evaluations() -> list[dict]:
    rows = {item["key"]: {**item, "evaluation_status":"Verified project evaluation"} for item in MODEL_CARDS}

    parking = _read_json("smart/Smart_Parking/outputs/v2/full_test_evaluation.json")
    metrics = parking["v2"]["metrics"]
    rows["smart_parking"].update({
        "dataset":f"Fixed date-held-out test split; {parking['images_evaluated']:,} parking crops",
        "sample_count":parking["images_evaluated"],
        "metrics":{k:metrics[k] for k in ("accuracy","precision_busy","recall_busy","f1_busy","macro_f1","roc_auc","pr_auc_average_precision","false_free_rate","false_busy_rate")},
        "confusion_matrix":metrics["confusion_matrix"],
        "threshold":metrics["threshold"],
        "evaluated_at":"Full test evaluation report",
    })

    crowd = _read_json("Crowd/Crowd/artifacts/evaluation_metrics.json")
    rows["crowd_prediction"].update({
        "dataset":f"Würzburg chronological validation, {crowd['validation_start']} to {crowd['validation_end']}",
        "sample_count":crowd["validation_rows"],
        "metrics":crowd["selected_model_metrics"],
        "baseline_metrics":crowd["baseline_metrics"],
        "evaluated_at":f"Validation through {crowd['validation_end']}",
    })

    waste = _read_json("integration/waste_evaluation.json")
    rows["waste_detection"].update({
        "dataset":waste["dataset_split"],
        "sample_count":waste["images"],
        "object_count":waste["instances"],
        "metrics":waste["metrics"],
        "evaluated_at":waste["evaluated_at"],
    })

    # These metrics are the values recorded in the project evaluation summary
    # and recommendation report. Do not present them as comparable test setups.
    rows["fire_smoke"].update({
        "dataset":"1,486 held-out indoor images",
        "sample_count":1486,
        "metrics":{"accuracy_argmax":0.889,"macro_f1_argmax":0.886,"accuracy_fire_threshold":0.862,"fire_recall_threshold":0.908},
        "evaluated_at":"Existing project evaluation report",
        "error_note":"Confusion-matrix image artifacts exist; raw count values are not included in the structured report.",
    })
    rows["sales_prediction"].update({
        "dataset":"UK Online Retail II; final 90 days held out",
        "sample_count":90,
        "metrics":{"mae":11635,"rmse":21811,"wape":0.265},
        "evaluated_at":"Existing project evaluation report",
    })
    rows["recommendation"].update({
        "dataset":"Time-split Instacart offline test; 20,000 customers",
        "sample_count":20000,
        "metrics":{"precision_at_10":0.2388,"recall_at_10":0.2958},
        "evaluated_at":"Recommendation evaluation report",
        "error_note":"Ranking metrics use the report's default 8 repeat / 2 discovery configuration.",
    })
    sentiment = _read_json("integration/customer_sentiment_validation_metrics.json")
    rows["customer_sentiment"].update({
        "evaluation_status":sentiment["evaluation_status"],
        "dataset":sentiment["dataset"],
        "sample_count":None,
        "metrics":sentiment["metrics"],
        "evaluated_at":sentiment["evaluated_at"],
        "error_note":sentiment["limitations"],
    })
    return [rows[item["key"]] for item in MODEL_CARDS]

