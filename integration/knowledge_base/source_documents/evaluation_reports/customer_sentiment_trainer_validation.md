# Customer Sentiment Trainer Validation Log

Source: `yelp_distilbert/checkpoint-17500/trainer_state.json`, `global_step=17500`.

| Metric | Validation value |
|---|---:|
| Accuracy | 95.43% |
| Precision | 95.37% |
| Recall | 95.49% |
| F1 | 95.43% |

These numbers are the Trainer's validation metrics recorded at checkpoint step 17,500. They are **not independent held-out test results**. The delivered artifacts do not specify validation sample count, full split construction, or complete dataset provenance, so those details are not inferred here. The model configuration is binary (`negative` / `positive`); the prediction script assigns `neutral` using a configurable probability band after inference.
