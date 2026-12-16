# Final implementation report

Updated: 2026-12-06

## Delivered

- Modular FastAPI backend in `mall_system/api.py`, documented through OpenAPI/Swagger.
- SQLAlchemy database layer with configurable `DATABASE_URL`, SQLite default, typed model result tables, execution/error tracking, persistent chat, repository CRUD helpers, and foreign-key cascades.
- Independent lazy/cached inference adapters for the seven registered models, including the newly added customer sentiment classifier. Original model weights and prediction source files remain unchanged.
- English-only Streamlit command center in `streamlit_app.py` with a seven-model analytics overview, seven model detail/playground pages, task-grouped evaluation, model cards, a simplified plain-language AI Performance Report, Guided Demo Mode, and a persistent Gemini assistant. The previous Streamlit entrypoint is preserved as `streamlit_app.legacy.py`.
- Evaluation API in `mall_system/evaluation.py` surfaces verified report metadata and reads the current Smart Parking V2, Crowd, and Waste metrics from structured evaluation artifacts.
- Gemini tool-calling agent using the official `google-genai` Interactions API, configurable model/API key, persistent provider-backed session context, and a fixed read-only tool allowlist.
- Setup, model-contract, schema/ERD, agent, and API documentation; `.env.example`; database initialization command; database CRUD/persistence test.

## Models and actual inference checks

Each endpoint was exercised against the original local artifact and returned HTTP 200:

| Model | Test input | Observed output |
|---|---|---|
| Fire & Smoke | Existing `cookingfires.jpg` | `fire`, confidence 0.9449; threshold decision. A real classifier output, not a verified operational incident. |
| Smart Parking | One existing Free stall crop | `Free`, confidence 0.9922, available true. |
| Sales Prediction | 2-day forecast using supplied history through 2011-11-01 | 2011-11-02: 46,549.75; 2011-11-03: 55,382.78. UK retail demonstration data. |
| Crowd Prediction | 2024-09-16, 12:00, Schoenbornstrasse sample | 2,599 predicted pedestrians/hour. Würzburg proxy, not mall counts. |
| Recommendations | Supplied two-order Instacart example | Ranked product recommendations returned, including Banana. Instacart IDs. |
| Waste Management | Existing held-out test image | 0 generic waste detections at confidence threshold 0.25. This model does not measure fill percentage. |

These checks prove the adapters executed the real inference paths; they do not establish mall-site accuracy or operational readiness.

## Database tables

`prediction_runs`, `fire_events`, `parking_records`, `sales_predictions`, `crowd_predictions`, `recommendation_results`, `waste_records`, `model_executions`, `error_logs`, `chat_sessions`, and `chat_messages`. See [DATABASE.md](DATABASE.md) for ERD, constraints and formulas.

## API routes

- `GET /health`, `GET /api/v1/models`, `GET /api/v1/evaluations`
- `POST /api/v1/fire/predict`
- `POST /api/v1/parking/predict`
- `POST /api/v1/sales/predict`
- `POST /api/v1/crowd/predict`
- `POST /api/v1/recommendations/predict`
- `POST /api/v1/waste/predict`
- `GET /api/v1/dashboard/overview`
- `GET /api/v1/dashboard/analytics`
- `GET /api/v1/runs`, `GET /api/v1/activity`
- `POST /api/v1/agent/chat`, `GET /api/v1/agent/sessions`, `GET /api/v1/agent/sessions/{session_id}`

## Verification performed

- Python compilation passed for backend, dashboard, initializer, and database test modules.
- SQLite test passed: schema creation, create/read/list/update/delete, typed FireEvent foreign-key cascade, and retrieval from a new session after close/reopen.
- During the original six-model rollout, FastAPI exposed all six prediction routes and inference was checked for each. See the seventh-model addendum below for customer sentiment endpoint verification.
- The original six run records were retrievable after a separate Python process opened the database.
- Streamlit `AppTest` rendered the new Overview and all 8 other navigation pages, plus the Guided Demo entry action, with zero script exceptions.
- Official Gemini function schemas and SDK request config constructed successfully with installed `google-genai`.
- The local mocked test verified a complete Interactions function-call/result cycle. `gemini-3.1-flash-lite` later returned HTTP 503 for high demand. Google reported `gemini-2.5-flash-lite` unavailable to new users and recommended `gemini-3.5-flash-lite`; both a live greeting and a live Smart Parking V2 function-call request succeeded on `gemini-3.5-flash-lite` with HTTP 200. The tool returned the verified 88.77% accuracy and the 102,576-crop test set.
- The new evaluation, model registry, activity, and chat-session endpoints returned HTTP 200. The evaluation API reports Smart Parking V2 at 88.77% accuracy on its complete 102,576-crop test split.

## Limitations and remaining work

- No live mall cameras, POS integration, parking sensor feed, mall footfall counters, mall catalog, waste bin IDs, or calibrated waste-fill sensor are configured.
- Crowd, sales, and recommendations are public-data prototypes; Waste is class-agnostic object detection; Fire is not a certified life-safety system. Review source and caveats before demonstration or deployment.
- The Streamlit interface and assistant instructions are English-only. Transient provider overload is surfaced as a short retry message, and the failed question is retained in the chat session. Session isolation uses a caller-provided user key; authentication is not configured.
- SQLAlchemy `create_all` initializes the prototype schema. Use Alembic before evolving an existing production database.
- The user's referenced visual concept image was not present among the provided text attachment, so styling follows the exact textual palette and layout requirements.

## Startup

From the workspace root, follow [README.command-center.md](README.command-center.md). Start the API with:

```powershell
integration\.venv\Scripts\python.exe -m uvicorn mall_system.api:app --app-dir integration --host 127.0.0.1 --port 8000
```

Then start Streamlit in a second PowerShell window:

```powershell
integration\.venv\Scripts\python.exe -m streamlit run integration\streamlit_app.py --server.port 8501
```

## Seventh-model integration addendum

`customer_sentiment` registers the local DistilBERT model in `yelp_distilbert/`. The API accepts up to 100 review texts at `POST /api/v1/sentiment/predict`, stores aggregate/prediction labels and probabilities only, and does not save or return raw review text. The Streamlit page supports review analysis and a bundled synthetic sample. Gemini can retrieve its model card, validation metrics, and limitations.

The bundled trainer log at checkpoint 17,500 reports validation accuracy 95.43%, precision 95.37%, recall 95.49%, and F1 95.43%. These are validation metrics, not independent test results. Dataset split details and sample count are not included. Neutral output is a configurable probability threshold on a binary classifier, not a third trained class. See `customer_sentiment_validation_metrics.json`.
