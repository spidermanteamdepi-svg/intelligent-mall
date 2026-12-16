# Intelligent Mall integration foundation

A graduation-project demo wrapper for the six model workstreams. It includes a Streamlit UI, local SQLite run history, an initial PostgreSQL schema, API contracts, sample payloads and an evaluation summary.

## Current model status

- Fire/smoke, parking, sales, crowd, recommendations, and waste have local inference artifacts or code paths wired into the demo. Their source limitations are shown in the UI.
- Waste inference reports object detections only; it does not infer calibrated fill level or collection timing.
- Sales/crowd/recommendations use public/demo datasets. They must not be described as trained on this mall.

## Local run

See `RUN_DEMO.md`. The demo stores each request/result in SQLite. `schema.sql` is the PostgreSQL design for a future backend; it is not needed to run the local UI.

## Project evaluation

Read `EVALUATION.md`. Scores come from different datasets and protocols and should be presented separately, with limitations. `sample_inputs/` contains valid starting payloads for the non-image models.
