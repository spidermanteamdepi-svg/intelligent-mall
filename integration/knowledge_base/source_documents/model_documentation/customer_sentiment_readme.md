# Customer Sentiment Analysis

## Model and input

The added `yelp_distilbert` artifact is a DistilBERT sequence-classification model for customer review text. Its model configuration maps label 0 to `negative` and label 1 to `positive`. The prediction script tokenizes each review (maximum sequence length 256) and returns the positive-class probability.

The model accepts one or more review strings. Store labels are optional and are used only to group review scores into store-level averages.

## Output and neutral rule

Each review receives a `p_positive` score. The trained classifier has two labels; the script adds `neutral` as a probability band. With the default `low=0.4` and `high=0.6`, scores below 0.4 are negative, above 0.6 are positive, and values in between are neutral. These thresholds are configurable and do not mean the model was trained with a neutral class.

The script also computes positive, neutral, and negative counts, mean positive probability, and optional per-store scores and suggested review priority. These are model-based review summaries, not verified store quality measurements.

## Limits and privacy

The bundled folder name and prediction script identify Yelp review sentiment, but the delivered files do not fully document dataset provenance or the train/validation split. A validation log is available; no independent held-out test report was provided. The integration API accepts at most 100 reviews per request and does not save raw review text in SQLite or return it in prediction records. It saves aggregate counts and per-review labels/probabilities only.
