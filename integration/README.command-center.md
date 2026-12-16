# Intelligent Mall AI Command Center

The new implementation adds a FastAPI backend, SQLAlchemy/SQLite persistence, a premium dark Streamlit command center, seven model adapters, verified evaluation views, Gemini function calling, and a curated persistent Chroma RAG index. The English-only Streamlit interface includes a seven-model overview and seven model pages. The original demo and model files remain in place. See [PROJECT_INSPECTION.md](PROJECT_INSPECTION.md), [EVALUATION.md](EVALUATION.md), [DATABASE.md](DATABASE.md), [AGENT.md](AGENT.md), and `knowledge_base/README.md`.

## Setup (PowerShell)

```powershell
cd "C:\Users\alshy\OneDrive\Desktop\intilegnt mall"
python -m venv --system-site-packages integration\.venv
integration\.venv\Scripts\python.exe -m pip install -r integration\requirements.txt
Copy-Item integration\.env.example integration\.env
```

Open a second PowerShell window for each service:

```powershell
cd "C:\Users\alshy\OneDrive\Desktop\intilegnt mall"
integration\.venv\Scripts\python.exe -m uvicorn mall_system.api:app --app-dir integration --host 127.0.0.1 --port 8000
```

```powershell
cd "C:\Users\alshy\OneDrive\Desktop\intilegnt mall"
integration\.venv\Scripts\python.exe -m streamlit run integration\streamlit_app.py --server.port 8501 --server.address 127.0.0.1
```

Open `http://localhost:8501` for the dashboard and `http://127.0.0.1:8000/docs` for API docs. Set `GEMINI_API_KEY` in `integration/.env` (or the backend process environment) to enable chat. Set `GEMINI_MODEL` as needed. Set `DATABASE_URL` to select a database URL. Defaults store data in `integration/mall_system.sqlite3`.

To initialize the database without starting the API, run `integration\.venv\Scripts\python.exe integration\init_db.py` from the project root. API startup also initializes it automatically.

The project includes one sample input for each model. Run the samples once to save real benchmark predictions to the local dashboard (no file uploads required):

```powershell
integration\.venv\Scripts\python.exe integration\seed_sample_data.py
```

The seeder skips any module that already has a successful bundled sample. It uses the included fire, parking, waste, sales-history, crowd, recommendation, and synthetic customer-review examples. Sample predictions are clearly labeled and are not live mall telemetry. You can also rerun a module's included sample from its page.

## API

`GET /health`; `GET /api/v1/models`; `GET /api/v1/evaluations`; `GET /api/v1/dashboard/overview`; `GET /api/v1/dashboard/analytics?days=30`; `GET /api/v1/runs?model=fire_smoke&limit=50`; `GET /api/v1/activity?from_date=2026-12-01&to_date=2026-12-06`.

Predictions: `POST /api/v1/fire/predict`, `/parking/predict`, `/sales/predict`, `/crowd/predict`, `/recommendations/predict`, `/waste/predict`, `/sentiment/predict`. Image endpoints accept multipart `image`; structured endpoints accept JSON. Sentiment accepts a list of review texts and does not retain raw reviews in SQLite. RAG ingestion is controlled with `integration/ingest_knowledge.py`. Agent: `POST /api/v1/agent/chat`, `GET /api/v1/agent/sessions`, and `GET /api/v1/agent/sessions/{session_id}`.

## Notes

No live camera source is configured. Sales and crowd predictions use public benchmark data, recommendation item IDs are from Instacart, and waste detections do not measure bin fullness. Confirm fire classifier outputs with trained personnel; this prototype is not a certified safety system.
