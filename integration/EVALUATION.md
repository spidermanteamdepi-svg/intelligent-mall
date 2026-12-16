# Evaluation summary for the graduation presentation

The numbers below reproduce the model reports already present in this workspace. They use different datasets, splits, and metrics; they are evidence for prototype performance on those benchmarks, not a head-to-head comparison or proof of mall performance.

| Model | Reported evaluation | Dataset/protocol | Current interpretation |
|---|---|---|---|
| Fire & smoke | Argmax: accuracy 0.889, macro-F1 0.886; fire-threshold mode: accuracy 0.862, fire recall 0.908 | 1,486 held-out images; calibration on validation split | Research image classifier only; guide says it is not a certified safety system. |
| Smart parking (V2) | Accuracy 88.77%; Busy precision 74.02%; Busy recall 99.29%; Busy F1 84.81%; macro-F1 87.95%; ROC-AUC 0.9417; PR-AUC 0.8486 | All 102,576 valid crops in the fixed date-held-out Test split; threshold selected on Validation only | Current adapter uses V2. It does not find stalls in full camera images. False Busy errors are concentrated on two dates; see `smart/Smart_Parking/outputs/v2_full_test_error_analysis.md`. |
| Sales | MAE 11,635; RMSE 21,811; WAPE 26.5% | Last 90 days held out from UK Online Retail II history | Benchmark result for an online retailer, not mall stores. |
| Crowd | MAE 154.40; RMSE 320.15 people/hour | Chronological validation, Würzburg street counters, 2023-08-14 to 2024-09-15 | Street-counter proxy; validate against mall entrance/zone counts. |
| Recommendations | Precision@10 0.2388; Recall@10 0.2958 for default 8-repeat/2-discover | Time-split offline test on 20,000 Instacart customers | No online A/B test; catalog IDs do not match the mall. |
| Waste | Precision 0.680; Recall 0.553; mAP@0.5 0.578; mAP@0.5:0.95 0.335 | 60-image held-out test set; 69 objects; 3 source labels mapped to the model's single `waste` class | Class-agnostic object detection only, not bin fill percentage or pickup need. |
| Customer sentiment | Validation accuracy 95.43%; precision 95.37%; recall 95.49%; F1 95.43% | Trainer validation log at checkpoint step 17,500; sample count and split details are not present | Validation metrics only, not an independent test result. Binary negative/positive classifier; neutral is threshold post-processing. See `customer_sentiment_validation_metrics.json`. |

## What makes this evaluation defensible

- Keep each model's original holdout protocol and report source alongside its score.
- Do not average accuracy, recall, MAE, WAPE, and Precision@K into a single score; they measure different tasks and scales.
- State unavailable evidence explicitly rather than inventing a result. The waste evaluation script writes measured test metrics to `integration/waste_evaluation.json`; it maps the three source waste types to the detector's single generic class because the supplied weights only predict `waste`.
- For a stronger final project, run a small labeled local demo set and report per-class precision/recall, confusion matrix, and sample size; mark it as a local pilot, not a production guarantee.
- For fire/security, discuss false negatives and false alarms, and keep human review in the loop.
