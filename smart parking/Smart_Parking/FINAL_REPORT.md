# Smart Parking AI — Run Report

## Scope and dataset

The workspace contains the PKLot v2 640 Roboflow COCO export, not the XML dataset described in the request. The pipeline used the supplied explicit COCO categories and boxes; it did not infer labels from image appearance.

- Source frames: 12,416 JPEGs at 640×640 (train 8,691; valid 2,483; test 1,242).
- COCO annotations: 711,856. Categories: `space-empty` → Free (376,121); `space-occupied` → Busy (335,735).
- Source checks: zero missing files, zero unreadable/corrupted frames, zero invalid boxes, zero exact duplicate frame files, and dimensions matched COCO metadata.
- The export has no stable physical stall ID or camera/lot ID. Date/session was parsed from each source filename. The `parking_space_id` column is intentionally blank; annotation IDs are recorded separately because they do not identify a physical space across frames.
- The publisher stretched source imagery to 640×640. Crops therefore inherit that transformed geometry.

## Extraction and preparation

All 711,856 annotations produced crops successfully: 376,121 Free and 335,735 Busy; zero invalid annotations or crop failures. COCO `xywh` boxes were cropped inside image bounds. The crop audit trail is `dataset/metadata/extracted_samples.csv`; a random representative visual review is at `outputs/dataset_contact_sheet.png`.

The provided partitions shared recording dates, so the split manifests regrouped all samples from one parsed date into one partition (seed 42):

| Split | Crops | Free | Busy |
| --- | ---: | ---: | ---: |
| Train | 500,760 | 248,996 | 251,764 |
| Validation | 108,520 | 56,937 | 51,583 |
| Test | 102,576 | 70,188 | 32,388 |

No date group crosses splits. Near-duplicate perceptual hashes were not computed, so repeated visual patterns across different dates or crops may still cross splits. Source-frame exact hashing found no identical frames. Crop-level exact duplicate scanning was not completed independently. The model evaluation used a seeded, class-balanced subset of 2,500 examples per class from the test split; it is not a metric over every test crop.

## Hardware and training

Runtime: 8 logical CPUs, 17.07 GB RAM, Python 3.14.7, TensorFlow 2.22.0-rc0; no GPU was available. Training used batch size 32, seed 42, training-only random flip/rotation/zoom/contrast, and 8,000 examples per class. The CNN completed one epoch. MobileNetV2 completed one head-training epoch but the ImageNet weight download was blocked by the environment's network policy; it therefore started with random weights and is not a pretrained transfer-learning result.

Validation comparison used 5,000 balanced examples per model. The selected custom CNN achieved 91.78% validation accuracy, 98.16% Busy recall, 0.923 Busy F1, and 1.84% False Free rate at the selected threshold. The random-init MobileNetV2 predicted all samples Busy (50% accuracy, 100% False Busy rate) and was rejected.

## Final held-out test results

Selected architecture: custom CNN, chosen using validation Busy F1 and overall accuracy, with Busy recall prioritized subject to at least 75% validation accuracy. Threshold `P(Busy) >= 0.022839` achieved the validation target of at least 98% Busy recall while meeting that accuracy floor.

Test metrics on 5,000 balanced, date-held-out samples:

- Accuracy: **86.42%**; ROC-AUC: **0.9027**.
- Busy precision: **80.42%**; Busy recall: **96.28%**; Busy F1: **0.8764**.
- Free precision: **95.37%**; Free recall: **76.56%**.
- Confusion matrix (actual rows Free/Busy; predicted columns Free/Busy): `[[1914, 586], [93, 2407]]`.
- False Free: **93** (3.72% of Busy test samples). False Busy: **586** (23.44% of Free test samples).

The low threshold deliberately favors catching Busy spaces; it increases false Busy calls. Confidence is the model's selected-class score and is not calibrated.

## Artifact and inference verification

- Selected model: `models/smart_parking_best.keras` — 3,878,715 bytes (about 3.70 MiB).
- Matching configuration and threshold: `models/model_config.json`.
- A fresh Python process imported `predict_parking`, loaded the saved model, predicted five unseen test crops, and JSON-serialized all result dictionaries. All five matched their labels in this spot check. Missing-file and unreadable-image error handling checks also passed; see `outputs/inference_verification.json`.
- Inference accepts one individual stall crop (not a full camera frame):

```python
from src.predict import predict_parking

result = predict_parking("one_space_crop.jpg", parking_space_id="P001")
```

The returned object contains `parking_space_id`, `status`, `confidence`, and `available`. Missing files raise `FileNotFoundError`; unreadable images raise `ValueError`.

## Generated artifacts

- `src/`: inspection, extraction, preprocessing, training, evaluation, and inference modules.
- `dataset/processed/`: Free and Busy crop images.
- `dataset/metadata/`: extraction audit, exact train/validation/test manifests, and unusable rows.
- `outputs/`: inspection/extraction/split reports, model comparison and selection, metrics, plots, contact sheet, and sample predictions.
- `logs/extraction.log`: extraction audit log.

## Limitations

This is a working prototype, not a production-ready system. The CNN received one epoch because CPU training was very slow. MobileNetV2 could not use ImageNet weights because external downloads are blocked. The test metric is on a balanced subset rather than the entire test partition. Splitting by date cannot guarantee physical-stall separation, and no perceptual near-duplicate scan was run. The model classifies a supplied individual-space crop; it does not detect stall locations in a full camera image. A longer GPU run with ImageNet weights, more epochs, and physical-stall/camera grouping is recommended before deployment.
