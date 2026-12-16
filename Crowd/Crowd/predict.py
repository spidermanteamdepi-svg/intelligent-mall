"""Prediction function and small JSON CLI for the trained footfall model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from preprocessing import make_features

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "artifacts"


def load_artifact(model_dir: str | Path = DEFAULT_MODEL_DIR) -> tuple[XGBRegressor, dict]:
    directory = Path(model_dir)
    metadata = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
    model = XGBRegressor()
    model.load_model(directory / metadata["model_file"])
    return model, metadata


def predict_visitors(
    data: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> int | list[int]:
    """Predict total pedestrians for one row or a batch of rows.

    Required input: date plus hour (or a timestamp containing both), and
    streetname for the counting station. Temperature, weather, and incidents
    are optional; missing values use the training-data fallback.
    """
    single = isinstance(data, dict)
    if single:
        frame = pd.DataFrame([data])
    elif isinstance(data, pd.DataFrame):
        frame = data.copy()
    else:
        frame = pd.DataFrame(data)

    model, metadata = load_artifact(model_dir)
    features = make_features(
        frame,
        categories=metadata["categories"],
        base_date=metadata["base_date"],
        temperature_fill=metadata["temperature_fill"],
        feature_columns=metadata["feature_columns"],
    )
    prediction = model.predict(features)
    if metadata["target_transform"] == "log1p":
        prediction = np.expm1(prediction)
    counts = np.rint(np.maximum(prediction, 0)).astype(int).tolist()
    return counts[0] if single else counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSON file with one object or a list of objects")
    parser.add_argument("--output", help="Optional path for prediction JSON")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()

    input_path = Path(args.input)
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        result = {
            "input": payload,
            "predicted_n_pedestrians": predict_visitors(payload, args.model_dir),
        }
    elif isinstance(payload, list):
        predictions = predict_visitors(payload, args.model_dir)
        result = [
            {**row, "predicted_n_pedestrians": prediction}
            for row, prediction in zip(payload, predictions)
        ]
    else:
        raise ValueError("Input JSON must contain an object or a list of objects.")

    output = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
