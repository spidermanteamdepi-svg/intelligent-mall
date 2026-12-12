"""
predict.py - Sales Prediction (daily revenue forecast)

Usage from Python:
    from predict import forecast_sales
    result = forecast_sales(days_ahead=7)

Usage from terminal:
    python predict.py --days 7
    python predict.py --days 7 --as-of 2011-11-01
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from preprocessing import FEATURE_COLS, load_history, make_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.json")
HISTORY_PATH = os.path.join(BASE_DIR, "history.csv")

_model = None


def _get_model() -> XGBRegressor:
    global _model
    if _model is None:
        _model = XGBRegressor()
        _model.load_model(MODEL_PATH)
    return _model


def forecast_sales(days_ahead: int = 7, as_of: str = None) -> dict:
    """
    Forecast daily sales for the next `days_ahead` days (recursive forecasting).

    days_ahead : number of days to forecast (1-60)
    as_of      : optional date "YYYY-MM-DD". Only history up to this date is used,
                 and the forecast starts the day after. Default: end of the history.
    """
    try:
        if not isinstance(days_ahead, int) or not 1 <= days_ahead <= 60:
            raise ValueError("days_ahead must be an integer between 1 and 60")

        history = load_history(HISTORY_PATH)
        if as_of is not None:
            history = history.loc[: pd.Timestamp(as_of)]
        if len(history) < 60:
            raise ValueError("Not enough history (need at least 60 days)")

        model = _get_model()
        series = history.copy()
        forecasts = []

        for _ in range(days_ahead):
            next_day = series.index[-1] + pd.Timedelta(days=1)
            # add a placeholder for the day we want to predict, then read its features
            extended = pd.concat([series, pd.Series([np.nan], index=[next_day])])
            row = make_features(extended, dropna=False).iloc[[-1]][FEATURE_COLS]

            value = float(max(model.predict(row)[0], 0.0))
            series.loc[next_day] = value  # recursive: prediction becomes tomorrow's lag
            forecasts.append(
                {"date": next_day.strftime("%Y-%m-%d"), "predicted_sales": round(value, 2)}
            )

        return {
            "model": "sales_prediction",
            "status": "success",
            "granularity": "daily",
            "history_end": history.index[-1].strftime("%Y-%m-%d"),
            "forecasts": forecasts,
        }

    except Exception as e:  # return a clean error the backend can handle
        return {"model": "sales_prediction", "status": "error", "message": str(e)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--as-of", type=str, default=None)
    args = parser.parse_args()
    print(json.dumps(forecast_sales(args.days, args.as_of), indent=2))
