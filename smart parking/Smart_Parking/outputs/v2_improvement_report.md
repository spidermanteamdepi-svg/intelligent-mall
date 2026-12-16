# Smart Parking V2 — Improvement Report

## What was changed

V1 model, configuration, and inference implementation were backed up under `models/baseline_v1_backup/`. V2 is stored separately and does not replace the baseline. V2 uses a residual Conv2D CNN from scratch, with Batch Normalization, Dropout, Global Average Pooling, Adam, binary cross-entropy, and training-only augmentation.

## Experiments and training

| Experiment | Outcome |
|---|---|
| SeparableConv2D residual CNN pilot | Stopped after approximately 100 CPU minutes before its first checkpoint; this kernel path was too slow on this Windows CPU. No performance result claimed. |
| Improved CNN from scratch | Completed 2 epoch(s); best checkpoint selected by validation loss |
| MobileNetV2 ImageNet transfer learning | Not run: no valid local weights found; external download was previously blocked (WinError 10013). No random-weight run is described as transfer learning. |
| CNN training sample | {'Free': 8000, 'Busy': 8000} in the final run from the existing Train split |
| Samples per class by completed epoch | [16000, 8000] |
| Validation sample | {'Busy': 2500, 'Free': 2500} from the existing date-grouped Validation split |
| Epochs / batch sizes / seed | 2 / [64, 128] / 20261204 |

Augmentation was applied only to training rows. Checkpoint monitor: `val_loss`; EarlyStopping and ReduceLROnPlateau were enabled. The fixed Train/Validation/Test CSVs were not regenerated.

## Validation results and threshold

Threshold selection used 5,000 balanced Validation crops ({'Busy': 2500, 'Free': 2500}) and never used Test predictions. At the chosen threshold, Validation Accuracy was 99.30%, Busy Precision 99.16%, Busy Recall 99.44%, Busy F1 99.30%, Macro F1 99.30%, False Free 0.56%, and False Busy 0.84%; confusion matrix `[[TN, FP], [FN, TP]]` = `[[2479, 21], [14, 2486]]`. All three stated threshold targets were met on this validation sample.

## Threshold

V2 threshold: **0.18000000 Busy probability**. It was chosen only on the balanced Validation sample. Rationale: All three validation targets were met; selected the threshold with highest Macro F1, then accuracy. Targets were Busy Recall ≥97%, False Busy <10%, and False Free <3%; see `outputs/v2/validation_results.json` for which were achieved.

## Validation and test comparison

Test evaluation used the exact same reproducible 15,000-image stratified sample and labels as the previous baseline report (seed 2026); class counts were {'Free': 10264, 'Busy': 4736}. Thresholds were fixed before test inference.

| Metric | Baseline V1 | V2 | V2 − V1 |
|---|---:|---:|---:|
| Accuracy | 83.3733% | 88.2733% | +4.90 pp |
| Busy precision | 66.3221% | 73.2034% | +6.88 pp |
| Busy recall | 96.1782% | 99.1554% | +2.98 pp |
| Busy F1 | 78.5074% | 84.2256% | +5.72 pp |
| Macro F1 | 82.4751% | 87.4468% | +4.97 pp |
| Weighted F1 | 83.9373% | 88.6339% | +4.70 pp |
| False Free rate | 3.8218% | 0.8446% | -2.98 pp |
| False Busy rate | 22.5351% | 16.7479% | -5.79 pp |
| ROC-AUC | 90.0135% | 93.8921% | +3.88 pp |
| PR-AUC / Average Precision | 71.0679% | 84.5281% | +13.46 pp |

Baseline confusion matrix `[[TN, FP], [FN, TP]]`: `[[7951, 2313], [181, 4555]]`.
V2 confusion matrix `[[TN, FP], [FN, TP]]`: `[[8545, 1719], [40, 4696]]`.
Inference throughput on this machine, batch size 128: V1 89.8 images/s; V2 486.0 images/s (model loading excluded).

## Decision and limitations

V2 reduced False Busy while keeping Busy Recall within 2 percentage points of V1 on this held-out sample. It is a better candidate for further integration testing, not an automatic replacement.
- Test results were not used for architecture, threshold, or hyperparameter selection.
- The comparison is on a 15,000-image sample, not the complete 102,576-image Test split.
- Date grouping prevents same-day overlap, but camera/stall IDs are absent; cross-date physical-location overlap remains possible. Perceptual near-duplicate scans are not available.
- Training was configured for up to 20 epochs, with EarlyStopping, checkpointing, and ReduceLROnPlateau. Two epochs completed; the next epoch was interrupted after an unusually long CPU run without completing, so later epochs were not claimed. Epoch 2 took 592 seconds on CPU. Training used reproducible class-balanced samples from the existing Train split.
- Evaluation wall time: 205.6 seconds. Prediction time only: V1 167.1 seconds; V2 30.9 seconds, batch size 128.
- MobileNetV2 transfer learning remains untested because usable ImageNet weights were unavailable locally and download access is blocked.
- The classifier requires an individual parking-space crop; it does not detect stalls in full camera images.

## V2 artifacts

- Model/config: `models/v2/smart_parking_v2_best.keras`, `models/v2/model_config.json`.
- V2 predictor: `src/predict_v2.py` (`predict_parking(image_path, parking_space_id=None)`).
- Training/evaluation code: `src/train_v2.py`, `src/evaluate_v2.py`.
- Curves: `outputs/v2/roc_curve.png`, `outputs/v2/precision_recall_curve.png`.
- Confusion matrices: `outputs/v2/confusion_matrices.png`.
- Exact test sample: `outputs/v2/test_sample_manifest.csv`.
