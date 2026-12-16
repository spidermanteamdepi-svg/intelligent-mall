# Database schema

SQLite is the default; `DATABASE_URL` selects another SQLAlchemy-supported database. Tables initialize on API startup via SQLAlchemy metadata (`create_all`). This is suitable for the prototype. Production schema evolution should use Alembic migrations.

## Tables

- `prediction_runs`: shared request envelope, model key, status, timestamps, JSON input/output and error details.
- `fire_events`: one fire/smoke/safe classification per successful run, including confidence and class probabilities.
- `parking_records`: per-stall Free/Busy result and confidence. A null parking-space ID remains explicitly unidentified.
- `sales_predictions`: one dated forecast value per horizon point; forecast, not observed revenue.
- `crowd_predictions`: forecast time, station and pedestrian count; city street proxy.
- `recommendation_results`: ranked product recommendations and scores for a run.
- `waste_records`: generic waste detections and boxes. No fill percentage is represented.
- Customer sentiment results use `prediction_runs` JSON aggregates and per-review labels/probabilities; raw customer review text is not stored in SQLite.
- `model_executions`: inference status and duration by module.
- `error_logs`: backend/model/agent failures with timestamps.
- `chat_sessions` and `chat_messages`: persistent user-keyed conversation history, with cascading message deletion.

Typed result tables reference `prediction_runs.id` and cascade when a run is removed. Image bytes are held temporarily for inference and are not stored in SQLite.

```mermaid
erDiagram
  PREDICTION_RUNS ||--o| FIRE_EVENTS : classifies
  PREDICTION_RUNS ||--o| PARKING_RECORDS : classifies
  PREDICTION_RUNS ||--o{ SALES_PREDICTIONS : forecasts
  PREDICTION_RUNS ||--o{ CROWD_PREDICTIONS : forecasts
  PREDICTION_RUNS ||--o{ RECOMMENDATION_RESULTS : ranks
  PREDICTION_RUNS ||--o| WASTE_RECORDS : detects
  CHAT_SESSIONS ||--o{ CHAT_MESSAGES : contains
```

## KPI definitions

- Recorded predictions = count of rows in `prediction_runs`.
- Runs today = saved runs whose timestamp date matches the backend UTC date.
- Per-module activity = count of runs grouped by model key.
- Success/error counts = run status counts; no overall model performance score is calculated.
- Dashboard KPIs use the latest successful run for the relevant module. Empty modules show no data.
