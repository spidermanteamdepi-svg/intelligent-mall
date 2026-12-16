# Quick Test Evaluation

Evaluation of the existing saved CNN. No training, model updates, or threshold tuning were performed.

- Images evaluated: **15,000** of 102,576 Test Set crops
- Stratification: **10,264 Free** and **4,736 Busy** (seed 2026); source distribution was 70,188 Free / 32,388 Busy
- Batch size: **64**
- Busy threshold: **0.022839179263** (loaded from saved model config)
- Total evaluation time: **158.51 seconds** (includes model loading, sample preparation, inference, metrics, and report/plot generation)

## Metrics

| Metric | Result |
|---|---:|
| Accuracy | 83.3733% |
| Busy precision | 66.3221% |
| Busy recall | 96.1782% |
| Busy F1 | 78.5074% |
| Macro F1 | 82.4751% |
| Weighted F1 | 83.9373% |
| ROC-AUC | 0.900135 |
| False Free rate (Busy → Free) | 3.8218% |
| False Busy rate (Free → Busy) | 22.5351% |

## Confusion matrix

Rows are actual classes; columns are predictions. Order: Free, Busy.

| Actual \ Predicted | Free | Busy |
|---|---:|---:|
| Free | 7,951 | 2,313 |
| Busy | 181 | 4,555 |

## Comparison with previous balanced test sample

The previous evaluation used 5,000 samples (2,500 per class). The new sample follows the original Test Set class ratio, so raw metric changes reflect both class prevalence and sample size. Threshold is unchanged.

| Metric | Previous balanced 5,000 | New stratified 15,000 | Change (percentage points) |
|---|---:|---:|---:|
| Accuracy | 86.42% | 83.37% | -3.05 |
| Busy precision | 80.42% | 66.32% | -14.10 |
| Busy recall | 96.28% | 96.18% | -0.10 |
| Busy F1 | 87.64% | 78.51% | -9.13 |
| Macro F1 | 86.29% | 82.48% | -3.81 |
| Weighted F1 | 86.29% | 83.94% | -2.35 |
| ROC-AUC | 0.902659 | 0.900135 | -0.25 |
| False Free rate | 3.72% | 3.82% | +0.10 |
| False Busy rate | 23.44% | 22.54% | -0.90 |

## Limitations

- Metrics are on a reproducible 15,000-image stratified sample, not the full 102,576-image Test Set.
- The previous metric used a balanced 2,500-per-class sample; differences reflect both sample size and class prevalence.
- Threshold was read from the saved configuration and was not tuned on Test Set results.

Model file SHA-256 was identical before and after evaluation; model weights were not modified.
