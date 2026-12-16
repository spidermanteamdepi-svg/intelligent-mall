# Smart Parking AI Module

Binary classifier for a **single cropped parking space**. This model does not locate or detect parking spaces in a complete camera image. A detector or the COCO bounding boxes must provide the crop before calling inference.

## Dataset discovered in this workspace

The source data is the PKLot v2 640 Roboflow export at the workspace root (`train/`, `valid/`, `test/`). It contains 12,416 640×640 JPEG frames and 711,856 COCO annotations. The annotation categories map directly as `space-empty` → `Free` and `space-occupied` → `Busy`. The XML annotations mentioned in the original project request are not present; no labels are inferred from pixels. Source files are referenced in place and are not copied.

The source export is labeled CC BY 4.0. Publications should cite Almeida et al., “PKLot – A robust dataset for parking lot classification,” Expert Systems with Applications 42(11), 2015.

## Pipeline

From the workspace root, run:

```powershell
python -m Smart_Parking.src.inspect_dataset
python -m Smart_Parking.src.extract_parking_spaces
python -m Smart_Parking.src.preprocessing
python -m Smart_Parking.src.train --epochs 1 --batch-size 32
python -m Smart_Parking.src.evaluate
```

Extraction writes individual crops to `dataset/processed/Free` and `dataset/processed/Busy`, a row-level audit trail to `dataset/metadata/extracted_samples.csv`, logs to `logs/extraction.log`, and a representative montage to `outputs/dataset_contact_sheet.png`. The CSV records each bbox, source image/annotation, date group, original category, final label, and success/failure status.

Data splits are regrouped by recording date parsed from the PKLot filename because the supplied partitions share dates. This limits same-day sequence leakage. Distinct dates can still show the same physical stalls and fixed camera view. The source-frame scan found no exact duplicate files. Crop-level perceptual near-duplicate scanning was not performed; this remains a leakage limitation. The split CSVs are the canonical, reproducible assignments.

Training applies augmentation only to train batches. CNN pixels are rescaled to 0–1 inside the model. MobileNetV2 pixels are rescaled to -1–1 inside the model. The CPU-friendly default caps training to 8,000 images per class (1 epoch) and validation/test evaluation to 2,500 per class. Pass `--limit-per-class 0` to train on all available training crops, or `--resume` to continue from a saved epoch checkpoint and history. The selected threshold targets at least 98% Busy recall while requiring at least 75% validation accuracy when such a threshold exists; it then maximizes Busy F1. ImageNet MobileNetV2 weights could not be downloaded in this environment, so the comparison run used random initialization and is not a fair pretrained transfer-learning baseline. Test data was not used to choose the model or threshold. Check `outputs/evaluation_report.json` for the evaluated test sample scope.

## Inference API

Once `models/smart_parking_best.keras` and `models/model_config.json` have been created:

```python
from src.predict import predict_parking

result = predict_parking("one_space_crop.jpg", parking_space_id="P001")
print(result)
# {'parking_space_id': 'P001', 'status': 'Free', 'confidence': 0.96, 'available': True}
```

Run the example from the `Smart_Parking` directory (or import `Smart_Parking.src.predict` from the workspace root). `image_path` must point to one parking-space crop. `parking_space_id` is caller supplied and may be omitted. The function loads the model once per process, resizes to 224×224 RGB, and returns native Python values suitable for `json.dumps`. Missing files raise `FileNotFoundError`; unreadable images raise `ValueError`. Confidence is the selected class's model score and is not necessarily calibrated.

## Outputs

- `outputs/dataset_inspection.json`: source image, category, box, and pairing checks.
- `outputs/extraction_report.json`, `outputs/dataset_contact_sheet.png`: crop results and visual sample.
- `dataset/metadata/*_split.csv`: exact row-level assignments.
- `models/smart_parking_best.keras`, `models/model_config.json`: selected saved model and matching inference settings.
- `outputs/model_comparison.json`, `outputs/evaluation_report.json`: validation selection and held-out test results.
- `FINAL_REPORT.md`: actual run findings, metrics, verification, and limitations.
- `outputs/confusion_matrix.png`, `outputs/training_history.png`: plots.

The supplied images are resized to 640×640 by the dataset publisher, so their original camera geometry is unavailable. Bounding boxes are COCO axis-aligned boxes over that stretched image. For deployment, ensure the incoming crop uses the same parking-space boundaries and camera viewpoint as these training examples.
