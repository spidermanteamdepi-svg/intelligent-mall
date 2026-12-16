"""Train and evaluate a chronological XGBoost footfall forecast."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from preprocessing import (
    fit_category_values,
    make_features,
    normalize_time_data,
    target_column,
)


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
    }


def make_model(n_estimators: int, early_stopping_rounds: int | None = None) -> XGBRegressor:
    params = {
        "n_estimators": n_estimators,
        "max_depth": 8,
        "learning_rate": 0.04,
        "min_child_weight": 4,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 2.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "n_jobs": 4,
        "random_state": 42,
    }
    if early_stopping_rounds is not None:
        params["early_stopping_rounds"] = early_stopping_rounds
    return XGBRegressor(**params)


def transformed_prediction(model: XGBRegressor, features: pd.DataFrame, transform: str) -> np.ndarray:
    prediction = model.predict(features)
    if transform == "log1p":
        prediction = np.expm1(prediction)
    return np.maximum(prediction, 0.0)


def weekly_baseline(train: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
    train_keys = train.assign(
        weekday=train["_date"].dt.dayofweek,
        hour=train["_hour"].astype(int),
    )
    validation_keys = validation.assign(
        weekday=validation["_date"].dt.dayofweek,
        hour=validation["_hour"].astype(int),
    )
    grouped = train_keys.groupby(["streetname", "weekday", "hour"])["_target"].mean()
    station_mean = train_keys.groupby("streetname")["_target"].mean()
    global_mean = float(train_keys["_target"].mean())
    keys = zip(validation_keys["streetname"], validation_keys["weekday"], validation_keys["hour"])
    return np.asarray([
        grouped.get(key, station_mean.get(key[0], global_mean))
        for key in keys
    ], dtype="float64")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to Kaggle train.csv")
    parser.add_argument("--artifacts", default="artifacts", help="Output directory")
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    args = parser.parse_args()

    data_path = Path(args.data)
    output_dir = Path(args.artifacts)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_path)
    normalized = normalize_time_data(raw)
    target_name = target_column(raw)
    normalized["_target"] = pd.to_numeric(raw[target_name], errors="coerce")
    normalized = normalized.dropna(subset=["_date", "_hour", "_target"])
    normalized = normalized[normalized["_hour"].between(0, 23)].copy()
    normalized = normalized.sort_values(["_date", "_hour", "streetname"]).reset_index(drop=True)
    normalized["_target"] = normalized["_target"].clip(lower=0)

    all_dates = pd.Index(normalized["_date"].drop_duplicates().sort_values())
    if len(all_dates) < 10:
        raise ValueError("At least 10 distinct dates are required for a time-based holdout.")
    if not 0.05 <= args.validation_fraction <= 0.5:
        raise ValueError("--validation-fraction must be between 0.05 and 0.5.")
    cutoff_index = int(len(all_dates) * (1.0 - args.validation_fraction))
    cutoff_index = min(max(cutoff_index, 1), len(all_dates) - 1)
    cutoff_date = pd.Timestamp(all_dates[cutoff_index])

    train_rows = normalized[normalized["_date"] < cutoff_date].copy()
    validation_rows = normalized[normalized["_date"] >= cutoff_date].copy()
    categories = fit_category_values(train_rows)
    temperature_fill = float(train_rows["_temperature"].median())
    if not np.isfinite(temperature_fill):
        temperature_fill = 0.0
    base_date = train_rows["_date"].min().strftime("%Y-%m-%d")

    x_train = make_features(train_rows, categories, base_date, temperature_fill)
    feature_columns = x_train.columns.tolist()
    x_validation = make_features(
        validation_rows, categories, base_date, temperature_fill, feature_columns
    )
    y_train = train_rows["_target"].to_numpy(dtype="float64")
    y_validation = validation_rows["_target"].to_numpy(dtype="float64")

    candidates: dict[str, dict] = {}
    for transform in ("raw", "log1p"):
        model = make_model(n_estimators=900, early_stopping_rounds=60)
        fit_target = np.log1p(y_train) if transform == "log1p" else y_train
        fit_validation = np.log1p(y_validation) if transform == "log1p" else y_validation
        model.fit(
            x_train,
            fit_target,
            eval_set=[(x_validation, fit_validation)],
            verbose=False,
        )
        prediction = transformed_prediction(model, x_validation, transform)
        candidates[transform] = {
            "model": model,
            "prediction": prediction,
            "metrics": regression_metrics(y_validation, prediction),
            "best_iteration": int(getattr(model, "best_iteration", model.n_estimators - 1)),
        }

    baseline_prediction = weekly_baseline(train_rows, validation_rows)
    baseline_metrics = regression_metrics(y_validation, baseline_prediction)
    selected_transform = min(
        candidates,
        key=lambda name: (
            0.5 * (
                candidates[name]["metrics"]["mae"] / baseline_metrics["mae"]
                + candidates[name]["metrics"]["rmse"] / baseline_metrics["rmse"]
            ),
        ),
    )
    selected = candidates[selected_transform]
    for candidate in candidates.values():
        candidate["balanced_score"] = 0.5 * (
            candidate["metrics"]["mae"] / baseline_metrics["mae"]
            + candidate["metrics"]["rmse"] / baseline_metrics["rmse"]
        )

    # Refit the selected setup on all available history for the shipped artifact.
    final_categories = fit_category_values(normalized)
    final_temperature_fill = float(normalized["_temperature"].median())
    if not np.isfinite(final_temperature_fill):
        final_temperature_fill = 0.0
    final_base_date = normalized["_date"].min().strftime("%Y-%m-%d")
    x_all = make_features(normalized, final_categories, final_base_date, final_temperature_fill)
    final_model = make_model(n_estimators=selected["best_iteration"] + 1)
    final_target = normalized["_target"].to_numpy(dtype="float64")
    if selected_transform == "log1p":
        final_target = np.log1p(final_target)
    final_model.fit(x_all, final_target, verbose=False)
    final_model.save_model(output_dir / "footfall_xgboost.json")

    validation_results = validation_rows[["_date", "_hour", "streetname"]].copy()
    validation_results["_actual"] = y_validation
    validation_results["_predicted"] = selected["prediction"]
    by_station = {}
    for station, group in validation_results.groupby("streetname"):
        by_station[str(station)] = regression_metrics(
            group["_actual"].to_numpy(), group["_predicted"].to_numpy()
        )

    metrics = {
        "dataset": data_path.name,
        "target": target_name,
        "model": "XGBoost regression",
        "target_transform": selected_transform,
        "validation_strategy": "chronological holdout; latest dates kept for validation",
        "validation_fraction": args.validation_fraction,
        "validation_start": cutoff_date.strftime("%Y-%m-%d"),
        "validation_end": normalized["_date"].max().strftime("%Y-%m-%d"),
        "train_rows": int(len(train_rows)),
        "validation_rows": int(len(validation_rows)),
        "distinct_dates": int(len(all_dates)),
        "selected_model_metrics": selected["metrics"],
        "baseline_metrics": baseline_metrics,
        "selection_criterion": "lowest mean of MAE and RMSE, each normalized by weekly-baseline metric",
        "candidate_metrics": {
            name: {
                **candidate["metrics"],
                "balanced_score": candidate["balanced_score"],
            }
            for name, candidate in candidates.items()
        },
        "best_iteration": selected["best_iteration"],
        "validation_metrics_by_station": by_station,
    }
    metadata = {
        "model_file": "footfall_xgboost.json",
        "target": target_name,
        "target_transform": selected_transform,
        "base_date": final_base_date,
        "temperature_fill": final_temperature_fill,
        "categories": final_categories,
        "feature_columns": x_all.columns.tolist(),
        "rounding": "nearest integer, clipped at zero",
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report_lines = [
        "# Evaluation Report",
        "",
        "## Dataset",
        "",
        f"- Source file: {data_path.name}",
        f"- Rows used: {len(normalized):,}; distinct dates: {len(all_dates):,}",
        f"- Date range: {normalized['_date'].min():%Y-%m-%d} to {normalized['_date'].max():%Y-%m-%d}",
        f"- Target: {target_name} (pedestrians per station per hour)",
        f"- Missing values in the supplied CSV: {int(raw.isna().sum().sum()):,}",
        "",
        "## Validation design",
        "",
        f"- Chronological split; training rows: {len(train_rows):,}; validation rows: {len(validation_rows):,}.",
        f"- Validation period: {metrics['validation_start']} to {metrics['validation_end']}.",
        "- Calendar and station features are derived from each row; validation dates are later than all training dates.",
        "",
        "## Results",
        "",
        "| Model | MAE (people/hour) | RMSE (people/hour) |",
        "|---|---:|---:|",
        f"| Weekly station/hour baseline | {baseline_metrics['mae']:.2f} | {baseline_metrics['rmse']:.2f} |",
        f"| Selected XGBoost ({selected_transform}) | {selected['metrics']['mae']:.2f} | {selected['metrics']['rmse']:.2f} |",
        "",
        "Candidate comparison:",
        "",
        "| Target scale | MAE | RMSE | Balanced score |",
        "|---|---:|---:|---:|",
    ]
    for name, candidate in candidates.items():
        report_lines.append(
            f"| {name} | {candidate['metrics']['mae']:.2f} | {candidate['metrics']['rmse']:.2f} | {candidate['balanced_score']:.4f} |"
        )
    report_lines.extend(["", "### Validation metrics by station", ""])
    report_lines.extend([
        "| Station | MAE | RMSE |",
        "|---|---:|---:|",
    ])
    for station, station_metrics in by_station.items():
        report_lines.append(
            f"| {station} | {station_metrics['mae']:.2f} | {station_metrics['rmse']:.2f} |"
        )
    report_lines.extend([
        "",
        "## Feature engineering and model",
        "",
        "- XGBoost with calendar fields, cyclic hour/weekday/year encodings, station, temperature, weather, and incident categories.",
        "- Two target scales (raw and log1p) were compared on the same chronological holdout. Selection minimizes the mean MAE/RMSE ratio relative to the weekly baseline.",
        "- The final artifact is refit on all supplied rows using the selected candidate and tree count.",
        "",
        "## Interpretation",
        "",
        "MAE is the average absolute forecast error. RMSE gives larger errors more weight. These metrics estimate performance on later Würzburg street-count observations; they do not directly measure visitors entering a specific mall.",
        "",
    ])
    report_path = output_dir / "evaluation_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(json.dumps({
        "artifact": str(output_dir / "footfall_xgboost.json"),
        "report": str(report_path),
        "selected_transform": selected_transform,
        "baseline": baseline_metrics,
        "selected_model": selected["metrics"],
        "validation_start": metrics["validation_start"],
    }, indent=2))


if __name__ == "__main__":
    main()
