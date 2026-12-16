# Crowd Footfall Prediction

Hourly footfall forecasting with XGBoost, using Kaggle's Foot Traffic in Wuerzburg training data.

The Kaggle data measures pedestrians passing three city-center street counters. It is useful for practicing footfall forecasting, but is a proxy for mall demand rather than a count of people entering a specific mall.

## Dataset

Download train.csv from the [Kaggle competition data page](https://www.kaggle.com/competitions/foot-traffic-wue/data). Kaggle may ask you to sign in and accept the competition rules. The supplied file used for this run covers 2019-04-02 through 2024-09-15.

The training script accepts the CSV path directly and does not require copying the raw Kaggle data into this project.

## Setup

Python 3.13 was used for this run. Install the packages with:

~~~powershell
python -m pip install -r requirements.txt
~~~

## Train and evaluate

~~~powershell
python train.py --data "C:/Users/abdel/Downloads/train.csv"
~~~

The script makes a chronological holdout from the latest 20% of distinct dates, compares raw-count and log1p target scales, selects the best balance of MAE and RMSE relative to a weekly station/hour baseline, then fits the shipped model on all supplied rows.

Outputs are written under artifacts/:

- footfall_xgboost.json: XGBoost model artifact
- model_metadata.json: feature order, category values, and inference settings
- evaluation_report.md: MAE/RMSE report, baseline comparison, and station breakdown
- evaluation_metrics.json: machine-readable metrics

## Predict

Edit sample_input.json or create another JSON object with date, hour, and streetname. Temperature, weather_condition, and incidents are optional.

~~~powershell
python predict.py --input sample_input.json --output sample_output.json
~~~

Python API:

~~~python
from predict import predict_visitors

count = predict_visitors({
    "date": "2024-09-16",
    "hour": 12,
    "streetname": "Schoenbornstrasse",
    "temperature": 18,
    "weather_condition": "partly-cloudy-day",
    "incidents": "no_incident",
})
print(count)
~~~

For missing weather or temperature, the prediction function uses an unknown weather category and the training median temperature. Output is a non-negative rounded count.

## Files

- preprocessing.py: timestamp handling and date/time feature engineering
- train.py: temporal split, XGBoost training, MAE/RMSE evaluation, and artifact creation
- predict.py: batch or single-row prediction function and JSON command line
- sample_input.json: example prediction request
