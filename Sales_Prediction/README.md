# Sales Prediction - Intelligent Mall

Forecasts **daily sales (revenue)** for the next N days using an XGBoost regressor
trained on lag, rolling-average and calendar features.

> **Data note:** the model is trained on the *Online Retail II* dataset (a UK online retailer,
> Dec 2009 - Dec 2011), not on real mall data. Forecast dates therefore continue from the
> end of that dataset (2011-12-09), and results must be presented as a model demonstration,
> not as real mall sales.

## Files

| File | Purpose |
|---|---|
| `model.json` | Trained XGBoost model (trained on all available data) |
| `history.csv` | Daily revenue history (`Date, Revenue`). Required: lag features are built from it |
| `preprocessing.py` | Feature engineering (same logic used in training) |
| `predict.py` | Prediction function + command line interface |
| `requirements.txt` | Python dependencies |
| `evaluation_report.pdf` | Evaluation results and limitations |
| `sample_input/`, `sample_output.json` | Example call and response |

## Install

```bash
pip install -r requirements.txt
```

## Usage

**Python (for the Backend / FastAPI):**
```python
from predict import forecast_sales

result = forecast_sales(days_ahead=7)                      # from the end of the history
result = forecast_sales(days_ahead=7, as_of="2011-11-01")  # from a past date (demo / validation)
```

**Command line:**
```bash
python predict.py --days 7
python predict.py --days 7 --as-of 2011-11-01
```

### Parameters
| Name | Type | Description |
|---|---|---|
| `days_ahead` | int (1-60) | Number of days to forecast |
| `as_of` | str `YYYY-MM-DD`, optional | Use only history up to this date; the forecast starts the next day |

### Output (success)
```json
{
  "model": "sales_prediction",
  "status": "success",
  "granularity": "daily",
  "history_end": "2011-11-01",
  "forecasts": [
    {"date": "2011-11-02", "predicted_sales": 46549.75}
  ]
}
```

### Output (error)
```json
{"model": "sales_prediction", "status": "error", "message": "days_ahead must be an integer between 1 and 60"}
```

## How it works

1. Daily revenue = sum of `Quantity x Price` per day (after cleaning cancellations, non-positive values and non-product codes).
2. Features: `lag_1, lag_7, lag_14, lag_28`, `roll_mean_7, roll_mean_28`, `day_of_week, month, week_of_year, is_month_end`.
3. Multi-day forecasts are **recursive**: each predicted day is appended to the history and used as a lag for the next day.

## Results (hold-out: last 90 days, 2011-09-11 to 2011-12-09)

| Model | MAE | RMSE | WAPE |
|---|---|---|---|
| Naive (same day last week) | 15,121 | 24,568 | 34.4% |
| Moving average (7 days) | 20,549 | 28,965 | 46.8% |
| **XGBoost** | **11,635** | **21,811** | **26.5%** |

Details in `evaluation_report.pdf`.

## Limitations

- Trained on a UK online retailer's data, not a mall.
- The last day in the dataset (2011-12-09, about 198k) is an outlier. Forecasting from the very end of the history
  is inflated by it (the error carries through the recursive steps). For demos use `--as-of 2011-12-08`.
- Errors grow with the forecast horizon because of recursive forecasting; short horizons (1-7 days) are the intended use.
- No holiday calendar feature; closure periods (e.g. late December) are only learned indirectly from the calendar features.
- The final model is trained on all data, so comparing its output with past days inside the history is *not* a valid evaluation.
  The honest accuracy figures are the hold-out results above.
