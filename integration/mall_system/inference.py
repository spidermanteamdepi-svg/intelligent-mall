from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_cache: dict[str, object] = {}
_lock = threading.RLock()

MODEL_INFO = [
 {"key":"fire_smoke","name":"Fire & Smoke Detection","source":"Indoor image benchmark; research prototype, not a certified safety system."},
 {"key":"smart_parking","name":"Smart Parking","source":"PKLot; classifies one pre-cropped parking stall."},
 {"key":"sales_prediction","name":"Sales Prediction","source":"UK Online Retail II 2009–2011; not mall POS data."},
 {"key":"crowd_prediction","name":"Crowd Prediction","source":"Würzburg street-counter proxy; not mall visitor counts."},
 {"key":"recommendation","name":"Recommendation System","source":"Instacart product IDs; demonstration catalog only."},
 {"key":"waste_detection","name":"Waste Management","source":"Generic one-class waste object detector; no bin fill measurement."},
 {"key":"customer_sentiment","name":"Customer Sentiment Analysis","source":"Bundled DistilBERT review classifier; binary negative/positive model with a probability-based neutral band. Dataset split/provenance details are incomplete."},
]
MODEL_KEYS = {m["key"] for m in MODEL_INFO}
SAMPLE_IMAGES = {
    "fire_smoke": (ROOT / "deployment model/deployment model/cookingfires.jpg", "Included indoor fire and smoke image sample."),
    "smart_parking": (ROOT / "smart/Smart_Parking/dataset/processed/Busy/2013-03-20_11_50_06_jpg.rf.bf0daeaae52ff23b8ccce43ca836241c_ann240.jpg", "Included held-out PKLot crop for one occupied parking space."),
    "waste_detection": (ROOT / "Waste_Detection/Waste_Detection/dataset/images/test/test_00001.jpg", "Included waste test-set image."),
}

SAMPLE_TABULAR_INPUTS = {
    "sales_prediction": {"days_ahead": 7, "as_of": "2011-11-01"},
    "crowd_prediction": {"date": "2024-09-16", "hour": 12, "streetname": "Schoenbornstrasse", "temperature": 18, "weather_condition": "partly-cloudy-day", "incidents": "no_incident"},
    "recommendation": {"order_history": [[15290,1199,12980,7058,27845,29387,34358,3999,17794,47788,21403,29941,26209,44683,3481,31553,16521,42701,47734,36086,27243,39928,33055,32303,27925,25340,25640,4541,5022,18090,5746,10895],[26648,27845,1199,25693,14161,15290,7130,31553,29387,17861,7058,48795,651,31869,6631,47788,34358,32293,27156,16927],[10895,34358,1199,15290,27845,12980,7058,31869,47788,3999,26209,1529,21403,43205,17794,45633,28842,5746,13424,16521,29363,46906],[15290,3999,17794,36086,16521,11520,18090,39928,4541,25640,25340,29363,47788,3481,41787,45504,43713,27316,36305,48765],[14161,27845,25693,1199,34358,7130,29387,7058,6631,26648,651,31869,47788,46906,36086,45633,24654]], "k": 10, "n_discover": 2},
    "customer_sentiment": {"reviews": ["The staff were friendly and the food arrived hot.", "The wait was long and the meal was cold.", "It was fine, nothing special."], "low": 0.4, "high": 0.6},
}

def sample_image(model_key: str) -> tuple[Path, str]:
    path, description = SAMPLE_IMAGES[model_key]
    if not path.is_file():
        raise FileNotFoundError(f"Included sample image is missing: {path}")
    return path, description

def _import(name: str, rel: str):
    path = ROOT / rel
    if not path.exists(): raise FileNotFoundError(f"Model source not found: {path}")
    if name in {"mall_sales_predictor", "mall_crowd_predictor"}: sys.modules.pop("preprocessing", None)
    if str(path.parent) not in sys.path: sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module

def _cached(key, load):
    with _lock:
        if key not in _cache: _cache[key] = load()
        return _cache[key]

def run_inference(model_key: str, payload: dict, image: bytes | None = None, filename: str = "upload.jpg") -> dict:
    if model_key not in MODEL_KEYS: raise ValueError("Unknown model. Select one of the registered models.")
    if model_key in {"fire_smoke", "smart_parking", "waste_detection"}:
        if not image: raise ValueError("This model requires an uploaded image.")
        suffix = Path(filename).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}: raise ValueError("Image must be JPG, PNG, or WEBP.")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(image); image_path = Path(tmp.name)
        try:
            if model_key == "fire_smoke":
                model = _cached("fire", lambda: _import("mall_fire_predictor", "deployment model/deployment model/use_model.py").FireSmokeSafePredictor(str(ROOT / "deployment model/deployment model")))
                return model.predict(str(image_path))
            if model_key == "smart_parking":
                module = _cached("parking_module_v2", lambda: _import("mall_parking_predictor_v2", "smart/Smart_Parking/src/predict_v2.py"))
                return module.predict_parking(str(image_path), parking_space_id=payload.get("parking_space_id"))
            model = _cached("waste", lambda: __import__("ultralytics").YOLO(str(ROOT / "Waste_Detection/Waste_Detection/models/best.pt")))
            outputs = model.predict(source=str(image_path), conf=float(payload.get("confidence_threshold", .25)), verbose=False)
            detections = []
            for output in outputs:
                for box in output.boxes:
                    idx = int(box.cls.item())
                    detections.append({"class": output.names[idx], "confidence": round(float(box.conf.item()), 4), "box_xyxy": [round(float(x), 1) for x in box.xyxy[0].tolist()]})
            return {"detected_objects":len(detections), "detections":detections, "note":"Object detections only; this model does not estimate bin fullness or pickup need."}
        finally: image_path.unlink(missing_ok=True)
    if model_key == "sales_prediction":
        module = _cached("sales_module", lambda: _import("mall_sales_predictor", "Sales_Prediction (1)/Sales_Prediction/predict.py"))
        result = module.forecast_sales(int(payload.get("days_ahead", 7)), payload.get("as_of") or None)
        if result.get("status") != "success": raise ValueError(result.get("message", "Sales prediction failed"))
        return result
    if model_key == "crowd_prediction":
        required = ("date", "hour", "streetname")
        if any(k not in payload for k in required): raise ValueError("Crowd input requires date, hour, and streetname.")
        if not 0 <= int(payload["hour"]) <= 23: raise ValueError("hour must be from 0 to 23.")
        def load_crowd():
            from functools import lru_cache
            module=_import("mall_crowd_predictor", "Crowd/Crowd/predict.py")
            module.load_artifact=lru_cache(maxsize=2)(module.load_artifact)
            return module
        module = _cached("crowd_module", load_crowd)
        count = module.predict_visitors(payload)
        return {"predicted_visitors":int(count), "forecast_for":f"{payload['date']} {int(payload['hour']):02}:00", "station":payload["streetname"], "source":"Würzburg street-counter proxy; not mall visitor counts."}
    if model_key == "customer_sentiment":
        module = _cached("customer_sentiment_module", lambda: _import("mall_customer_sentiment", "yelp_distilbert/predict.py"))
        reviews = payload.get("reviews", [])
        if not reviews or any(not str(review).strip() for review in reviews): raise ValueError("Provide one or more non-empty customer reviews.")
        stores = payload.get("stores")
        if stores is not None and len(stores) != len(reviews): raise ValueError("Provide one store label per review, or omit stores.")
        model_path = str(ROOT / "yelp_distilbert")
        analyzed = module.analyze(reviews, stores, model_path=model_path, low=float(payload.get("low", .4)), high=float(payload.get("high", .6)))
        predictions = [{"review_index": index, "sentiment": item["sentiment"], "p_positive": item["p_positive"], **({"store": item["store"]} if "store" in item else {})}
                       for index, item in enumerate(analyzed["predictions"], start=1)]
        return {"model":"DistilBERT sequence classifier", "neutral_zone": analyzed["neutral_zone"], "summary": analyzed["summary"], "predictions": predictions,
                "stores": analyzed.get("stores", []), "note":"The model is trained with negative/positive labels. Neutral is assigned by the configured probability band; no independent held-out test report or split details are bundled."}
    if model_key == "recommendation":
        module = _cached("recommendation_module", lambda: _import("mall_recommendation_predictor", "Recommendation_Final (1)/Recommendation/predict.py"))
        return module.recommend(payload.get("order_history", []), int(payload.get("k", 10)), int(payload.get("n_discover", 2)))
    raise ValueError("No inference adapter is registered for this model.")

def evaluate_health() -> dict:
    paths = {
        "fire_smoke": ROOT / "deployment model/deployment model/model_final.keras",
        "smart_parking": ROOT / "smart/Smart_Parking/models/v2/smart_parking_v2_best.keras",
        "sales_prediction": ROOT / "Sales_Prediction (1)/Sales_Prediction/model.json",
        "crowd_prediction": ROOT / "Crowd/Crowd/artifacts/footfall_xgboost.json",
        "recommendation": ROOT / "Recommendation_Final (1)/Recommendation/artifacts/similarity.npz",
        "waste_detection": ROOT / "Waste_Detection/Waste_Detection/models/best.pt",
        "customer_sentiment": ROOT / "yelp_distilbert/model.safetensors",
    }
    return {key: {"artifact_present": path.is_file(), "path":str(path.relative_to(ROOT))} for key, path in paths.items()}
