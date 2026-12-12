"""
preprocessing.py - Sales Prediction
Feature engineering logic shared between training and prediction.
IMPORTANT: this must stay identical to what was used in the training notebook.
"""
import pandas as pd

LAGS = [1, 7, 14, 28]

FEATURE_COLS = [
    "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_mean_28",
    "day_of_week", "month", "week_of_year", "is_month_end",
]


def load_history(path: str) -> pd.Series:
    """Load daily revenue history (CSV with columns: Date, Revenue)."""
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    series = df["Revenue"].astype(float).asfreq("D", fill_value=0.0)
    series.name = "y"
    return series


def make_features(series: pd.Series, dropna: bool = True) -> pd.DataFrame:
    """Build lag / rolling / calendar features from a daily revenue series."""
    feat = series.rename("y").to_frame()

    for lag in LAGS:
        feat[f"lag_{lag}"] = feat["y"].shift(lag)

    # shift(1) so the current day is never used to predict itself (no leakage)
    feat["roll_mean_7"] = feat["y"].shift(1).rolling(7).mean()
    feat["roll_mean_28"] = feat["y"].shift(1).rolling(28).mean()

    feat["day_of_week"] = feat.index.dayofweek
    feat["month"] = feat.index.month
    feat["week_of_year"] = feat.index.isocalendar().week.astype(int)
    feat["is_month_end"] = feat.index.is_month_end.astype(int)

    return feat.dropna() if dropna else feat
