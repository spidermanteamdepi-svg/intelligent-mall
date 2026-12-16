"""Run each included project sample once and save its real model output locally."""

from __future__ import annotations

from sqlalchemy import select

from mall_system.database import PredictionRun, SessionLocal, init_db
from mall_system.inference import MODEL_INFO, SAMPLE_IMAGES, SAMPLE_TABULAR_INPUTS, sample_image
from mall_system.api import _execute


def has_successful_sample(model_key: str) -> bool:
    expected_note = SAMPLE_IMAGES[model_key][1] if model_key in SAMPLE_IMAGES else None
    expected_version = 2 if model_key == "smart_parking" else 1
    with SessionLocal() as db:
        rows = db.scalars(
            select(PredictionRun).where(
                PredictionRun.model_key == model_key,
                PredictionRun.status == "success",
            )
        ).all()
        return any(
            (row.input_data or {}).get("sample_run") is True
            and int((row.input_data or {}).get("model_version", 1)) == expected_version
            and (expected_note is None or (row.input_data or {}).get("source_note") == expected_note)
            for row in rows
        )


def main() -> None:
    init_db()
    results: list[str] = []
    for model in MODEL_INFO:
        key = model["key"]
        if has_successful_sample(key):
            results.append(f"SKIPPED {key}: sample already saved")
            continue
        try:
            if key in SAMPLE_IMAGES:
                path, note = sample_image(key)
                result = _execute(key, {"sample_run": True, "model_version": 2 if key == "smart_parking" else 1, "data_origin": "included_project_dataset", "source_note": note}, path.read_bytes(), path.name)
            else:
                result = _execute(key, {**SAMPLE_TABULAR_INPUTS[key], "sample_run": True, "model_version": 1, "data_origin": "included_project_dataset"})
            results.append(f"SAVED {key}: {result['status']}")
        except Exception as exc:
            results.append(f"FAILED {key}: {exc}")
    print("\n".join(results))


if __name__ == "__main__":
    main()
