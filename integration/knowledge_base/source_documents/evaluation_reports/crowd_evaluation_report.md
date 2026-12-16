# Evaluation Report

## Dataset

- Source file: train.csv
- Rows used: 82,821; distinct dates: 1,994
- Date range: 2019-04-02 to 2024-09-15
- Target: n_pedestrians (pedestrians per station per hour)
- Missing values in the supplied CSV: 0

## Validation design

- Chronological split; training rows: 54,096; validation rows: 28,725.
- Validation period: 2023-08-14 to 2024-09-15.
- Calendar and station features are derived from each row; validation dates are later than all training dates.

## Results

| Model | MAE (people/hour) | RMSE (people/hour) |
|---|---:|---:|
| Weekly station/hour baseline | 156.98 | 327.03 |
| Selected XGBoost (log1p) | 154.40 | 320.15 |

Candidate comparison:

| Target scale | MAE | RMSE | Balanced score |
|---|---:|---:|---:|
| raw | 167.53 | 297.00 | 0.9877 |
| log1p | 154.40 | 320.15 | 0.9813 |

### Validation metrics by station

| Station | MAE | RMSE |
|---|---:|---:|
| Kaiserstrasse | 134.12 | 243.90 |
| Schoenbornstrasse | 222.31 | 463.11 |
| Spiegelstrasse | 106.78 | 183.12 |

## Feature engineering and model

- XGBoost with calendar fields, cyclic hour/weekday/year encodings, station, temperature, weather, and incident categories.
- Two target scales (raw and log1p) were compared on the same chronological holdout. Selection minimizes the mean MAE/RMSE ratio relative to the weekly baseline.
- The final artifact is refit on all supplied rows using the selected candidate and tree count.

## Interpretation

MAE is the average absolute forecast error. RMSE gives larger errors more weight. These metrics estimate performance on later Würzburg street-count observations; they do not directly measure visitors entering a specific mall.
