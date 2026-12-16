# V2 Full Test Error Review

V2 made 11,517 errors across the 102,576-image Test split: 11,287 Free crops predicted Busy, and 230 Busy crops predicted Free. The False Busy rate is therefore the main remaining operational issue.

## Concentration by recording date

| Recording date | Free examples | False Busy | Date-specific False Busy rate |
|---|---:|---:|---:|
| 2012-11-07 | 10,024 | 7,931 | 79.12% |
| 2012-10-30 | 5,224 | 3,200 | 61.26% |

These two dates account for 11,131 of 11,287 False Busy errors (98.62%). Camera/lot IDs are unavailable in the export, so the exact source of this concentration cannot be established from metadata alone. It may reflect a date-specific visual/domain shift, annotation or crop issues, or both; this should be investigated before integration.

## Visual spot check

The contact sheet `outputs/v2/false_busy_high_confidence_review.png` shows selected high-confidence False Busy crops, including examples from the two dates above. Some crops appear car-like despite their Free label, but the original full-frame images were not available at the metadata paths for verification. Treat this as a warning to review the source annotations, not as a confirmed label-error count.

The complete error rows, scores, and available metadata are in `outputs/v2/full_test_v2_errors.csv`. A small set of near-threshold examples is in `outputs/v2/false_busy_examples.png` and `outputs/v2/false_free_examples.png`.
