"""Date/time cleanup and feature engineering for the footfall model."""

from __future__ import annotations

import numpy as np
import pandas as pd

UNKNOWN = "__unknown__"
CATEGORICAL_COLUMNS = ("streetname", "weather_condition", "incidents")


def normalize_time_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized date, hour, and supported feature aliases."""
    data = frame.copy()

    if "streetname" not in data.columns:
        for alias in ("location_name", "location", "street"):
            if alias in data.columns:
                data["streetname"] = data[alias]
                break
    if "temperature" not in data.columns and "temperature_in_oc" in data.columns:
        data["temperature"] = data["temperature_in_oc"]
    if "weather_condition" not in data.columns and "weather" in data.columns:
        data["weather_condition"] = data["weather"]

    source_datetime = None
    for column in ("timestamp", "datetime", "date_time"):
        if column in data.columns:
            source_datetime = pd.to_datetime(data[column], errors="coerce")
            break

    if "date" in data.columns:
        parsed_date = pd.to_datetime(data["date"], errors="coerce")
        if source_datetime is not None:
            parsed_date = parsed_date.fillna(source_datetime)
    elif source_datetime is not None:
        parsed_date = source_datetime
    else:
        raise ValueError("Input must include a 'date' or 'timestamp' column.")

    if "hour" in data.columns:
        parsed_hour = pd.to_numeric(data["hour"], errors="coerce")
        if source_datetime is not None:
            parsed_hour = parsed_hour.fillna(source_datetime.dt.hour)
    elif source_datetime is not None:
        parsed_hour = source_datetime.dt.hour
    elif parsed_date.dt.hour.ne(0).any():
        parsed_hour = parsed_date.dt.hour
    else:
        raise ValueError("Input must include 'hour' or a timestamp that contains time.")

    data["_date"] = parsed_date.dt.normalize()
    data["_hour"] = parsed_hour

    for column in CATEGORICAL_COLUMNS:
        if column not in data.columns:
            data[column] = UNKNOWN
        values = data[column].astype("string").str.strip()
        data[column] = values.fillna(UNKNOWN).replace("", UNKNOWN).astype(str)

    if "temperature" not in data.columns:
        data["temperature"] = np.nan
    data["_temperature"] = pd.to_numeric(data["temperature"], errors="coerce")
    return data


def fit_category_values(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Learn categorical vocabularies from the training partition only."""
    normalized = normalize_time_data(frame)
    result: dict[str, list[str]] = {}
    for column in CATEGORICAL_COLUMNS:
        observed = sorted(
            value for value in normalized[column].unique().tolist()
            if value != UNKNOWN
        )
        result[column] = [UNKNOWN, *observed]
    return result


def make_features(
    frame: pd.DataFrame,
    categories: dict[str, list[str]],
    base_date: str,
    temperature_fill: float,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Build model-ready calendar, weather, and one-hot categorical features."""
    data = normalize_time_data(frame)
    dates = data["_date"]
    hours = pd.to_numeric(data["_hour"], errors="coerce")
    weekday = dates.dt.dayofweek
    day_of_year = dates.dt.dayofyear
    date_origin = pd.Timestamp(base_date).normalize()

    features = pd.DataFrame(index=data.index)
    features["hour"] = hours
    features["weekday"] = weekday
    features["day"] = dates.dt.day
    features["month"] = dates.dt.month
    features["year"] = dates.dt.year
    features["day_of_year"] = day_of_year
    features["week_of_year"] = dates.dt.isocalendar().week.astype("float64")
    features["days_since_start"] = (dates - date_origin).dt.days
    features["is_weekend"] = (weekday >= 5).astype("float64")

    features["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours / 24)
    features["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    features["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    features["year_sin"] = np.sin(2 * np.pi * (day_of_year - 1) / 365.25)
    features["year_cos"] = np.cos(2 * np.pi * (day_of_year - 1) / 365.25)

    temperature = data["_temperature"]
    features["temperature"] = temperature.fillna(float(temperature_fill))
    features["temperature_missing"] = temperature.isna().astype("float64")

    for column in CATEGORICAL_COLUMNS:
        vocabulary = categories.get(column, [UNKNOWN])
        values = data[column].where(data[column].isin(vocabulary), UNKNOWN)
        for index, category in enumerate(vocabulary):
            features[f"{column}_cat_{index}"] = (values == category).astype("float64")

    if feature_columns is not None:
        features = features.reindex(columns=feature_columns, fill_value=0.0)
    return features.astype("float32")


def target_column(frame: pd.DataFrame) -> str:
    """Find the total footfall target in Kaggle or city-portal exports."""
    for candidate in ("n_pedestrians", "pedestrians_count"):
        if candidate in frame.columns:
            return candidate
    raise ValueError("Input CSV must include n_pedestrians or pedestrians_count.")
