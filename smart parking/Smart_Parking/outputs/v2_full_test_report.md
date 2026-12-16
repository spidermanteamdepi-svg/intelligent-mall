# Smart Parking — Full Test Set Evaluation

Evaluated all **102,576** valid crops from the fixed Test split (Free 70,188; Busy 32,388), batch size 128.
Thresholds were fixed before evaluation; the V2 threshold was selected on Validation only.

| Metric | Baseline V1 | V2 | V2 − V1 |
|---|---:|---:|---:|
| Accuracy | 83.7486% | 88.7722% | +5.02 pp |
| Busy Precision | 66.8042% | 74.0200% | +7.22 pp |
| Busy Recall | 96.4647% | 99.2899% | +2.83 pp |
| Busy F1 | 78.9403% | 84.8127% | +5.87 pp |
| Macro F1 | 82.8549% | 87.9534% | +5.10 pp |
| Weighted F1 | 84.2974% | 89.1108% | +4.81 pp |
| False Free Rate | 3.5353% | 0.7101% | -2.83 pp |
| False Busy Rate | 22.1192% | 16.0811% | -6.04 pp |
| ROC-AUC | 90.3334% | 94.1702% | +3.84 pp |
| PR-AUC / Average Precision | 72.0272% | 84.8629% | +12.84 pp |

Baseline confusion matrix `[[TN, FP], [FN, TP]]`: `[[54663, 15525], [1145, 31243]]`.
V2 confusion matrix `[[TN, FP], [FN, TP]]`: `[[58901, 11287], [230, 32158]]`.
V2 false-free errors: 230; false-busy errors: 11,287.
V1 inference: 940.9s (109.0 images/s); V2 inference: 163.1s (629.0 images/s); total wall time: 1124.2s.

Misclassified V2 crop paths and metadata are in `full_test_v2_errors.csv`; inspect these crops before considering production use.
The Test split has date grouping, but physical camera/stall identity overlap across dates cannot be ruled out.
