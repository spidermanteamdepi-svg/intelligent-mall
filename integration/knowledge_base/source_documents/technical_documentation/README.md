# Intelligent Mall AI Command Center

The new implementation adds a FastAPI backend, SQLAlchemy/SQLite persistence, a premium dark Streamlit dashboard, six model adapters, analytics, and an optional Gemini function-calling agent. The original demo and model files remain in place. See [PROJECT_INSPECTION.md](PROJECT_INSPECTION.md) for the inspected contracts and caveats, [DATABASE.md](DATABASE.md), and [AGENT.md](AGENT.md).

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
integration\.venv\Scripts\python.exe -m streamlit run integration\streamlit_app.py --server.port 8501
```

Open `http://localhost:8501` for the dashboard and `http://127.0.0.1:8000/docs` for API docs. Set `GEMINI_API_KEY` in `integration/.env` (or the backend process environment) to enable chat. Set `GEMINI_MODEL` as needed. Set `DATABASE_URL` to select a database URL. Defaults store data in `integration/mall_system.sqlite3`.

To initialize the database without starting the API, run `integration\.venv\Scripts\python.exe integration\init_db.py` from the project root. API startup also initializes it automatically.

## API

`GET /health`; `GET /api/v1/dashboard/overview`; `GET /api/v1/dashboard/analytics?days=30`; `GET /api/v1/runs?model=fire_smoke&limit=50`; `GET /api/v1/knowledge/status`.

Predictions: `POST /api/v1/fire/predict`, `/parking/predict`, `/sales/predict`, `/crowd/predict`, `/recommendations/predict`, `/waste/predict`, `/sentiment/predict`. Image endpoints accept multipart `image`; structured endpoints accept JSON. Customer sentiment accepts a list of reviews; raw review text is not retained in SQLite. Agent: `POST /api/v1/agent/chat` and `GET /api/v1/agent/sessions/{session_id}`. Use `python integration/ingest_knowledge.py --status` to inspect the curated document index.

## Notes

No live camera source is configured. No demonstration data is preloaded into operational tables. Empty means no inference has been run. Sales and crowd predictions are derived from supplied public datasets, recommendation item IDs are from Instacart, and waste detections do not measure fullness. Confirm fire classifier outputs with trained personnel; this prototype is not a certified safety system.
