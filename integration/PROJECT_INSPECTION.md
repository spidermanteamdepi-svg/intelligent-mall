# Project inspection report

Inspected the original six source folders and, on 2026-12-06, the newly added `yelp_distilbert/` review classifier. No model weights or source model files were modified. The workspace contains no Git repository metadata at its root. Before adding the new implementation, the existing integration README and dependency list were copied to `README.demo-backup.md` and `requirements.demo-backup.txt`.

| Module | Actual inference contract | Artifact / loader | Source and limitations |
|---|---|---|---|
| Fire & Smoke | Image path; RGB bilinear resize to 96×96, raw 0–255 float32; outputs `predicted_class`, confidence, class probabilities and decision rule for fire/smoke/safe. | `deployment model/deployment model/model_final.keras`; `FireSmokeSafePredictor` in `use_model.py`, lazy cached. | Indoor held-out images. Prototype, not certified life safety equipment. |
| Smart Parking | Image path to one stall crop; RGB resized to configured 224×224, pixel range 0–255 with model-embedded rescaling; outputs Free/Busy, confidence and availability. | `smart/Smart_Parking/models/smart_parking_best.keras` via `src/predict.py`; lazy loader. The v2 artifact is also present, with 224×224 / RGB / 0–255 config. | PKLot; no full-frame stall localization. The existing demo used baseline `predict.py`, preserved by the adapter. |
| Sales | `days_ahead` 1–60, optional historical cutoff date; recursive daily forecast list with dates and predicted values. | XGBoost `model.json` and local `history.csv`; `_get_model` lazy cache. | UK Online Retail II 2009–2011, not mall POS. |
| Crowd | Date, hour or timestamp, street counter name; temperature, weather and incidents optional. Integer pedestrian count. | XGBoost JSON + metadata under `Crowd/Crowd/artifacts`; preprocessing uses training vocabulary and temperature median. | Würzburg city street counters, not mall footfall. |
| Recommendations | `order_history` list of lists of integer product IDs, `k`, and `n_discover`; ranked items with product ID/name, type, and score. | Similarity sparse matrix, item priors, names and metadata; lazy load in `predict.py`. | Instacart product catalog; offline demo only, not mall catalog. |
| Waste Management | Image, YOLO confidence threshold; returns generic class detections, confidence and XYXY boxes. | `Waste_Detection/Waste_Detection/models/best.pt`; Ultralytics YOLO. | One-class detector. Does not provide bin identity, calibrated fullness or pickup timing. Held-out evaluation is documented in `waste_evaluation.json`. |
| Customer Sentiment Analysis | One or more review strings; optional store labels; `low` / `high` positive-probability thresholds. Returns negative/neutral/positive labels and probability summaries. | `yelp_distilbert/model.safetensors`; `predict.py` using DistilBERT sequence classification. | Binary negative/positive model; neutral is a post-processing band, not a trained class. Trainer validation metrics are available, but split provenance/sample count and an independent test report are not. The integration does not retain raw review text. |

## Existing implementation found

`integration/app.py` is a local Streamlit inference/history demo with SQLite runs and an evaluation view. `integration/server.py` is a custom `http.server` backend, not FastAPI; its chat responds with canned rules rather than Gemini. `schema.sql` is a PostgreSQL design draft. These files remain available. The new FastAPI, SQLAlchemy, and Streamlit implementation is separate under `mall_system/` and `streamlit_app.py`.

## Environment facts at inspection

Host Python is 3.14.7. The existing integration environment has TensorFlow, Ultralytics, XGBoost, Streamlit, and pandas. FastAPI, SQLAlchemy, Plotly, and `google.genai` were absent at inspection. Gemini inference requires a configured API key and network access at runtime.
