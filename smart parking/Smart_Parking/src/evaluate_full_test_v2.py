"""Compare the preserved V1 and V2 models on every row in the fixed Test split."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .common import ROOT, CLASS_TO_INDEX, write_json
from .evaluate_v2 import evaluate

BATCH_SIZE = 128
OUT = ROOT / "outputs" / "v2"


def main():
    started = time.perf_counter()
    split_path = ROOT / "dataset" / "metadata" / "test_split.csv"
    with split_path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r.get("class_label") in CLASS_TO_INDEX and r.get("extraction_status") == "success"]
    paths = [str(ROOT / r["crop_path"]) for r in rows]
    y = np.asarray([CLASS_TO_INDEX[r["class_label"]] for r in rows], dtype=np.int32)
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Test crops ({len(missing)}); first: {missing[0]}")

    def decode(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (224, 224), antialias=True)
        return tf.cast(image, tf.float32), label

    ds = (tf.data.Dataset.from_tensor_slices((np.asarray(paths, dtype=str), y))
          .map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
          .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    baseline_dir = ROOT / "models" / "baseline_v1_backup"
    baseline_path = baseline_dir / "smart_parking_best.keras"
    v2_path = ROOT / "models" / "v2" / "smart_parking_v2_best.keras"
    baseline_cfg = json.loads((baseline_dir / "model_config.json").read_text(encoding="utf-8"))
    v2_cfg = json.loads((ROOT / "models" / "v2" / "model_config.json").read_text(encoding="utf-8-sig"))
    hashes_before = {"baseline": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                     "v2": hashlib.sha256(v2_path.read_bytes()).hexdigest()}

    def predict(model_path):
        model = tf.keras.models.load_model(model_path)
        t0 = time.perf_counter()
        probs = model.predict(ds, verbose=0).reshape(-1).astype(np.float64)
        seconds = time.perf_counter() - t0
        del model
        return probs, seconds

    p1, sec1 = predict(baseline_path)
    p2, sec2 = predict(v2_path)
    m1 = evaluate(y, p1, float(baseline_cfg["decision_threshold_busy_probability"]))
    m2 = evaluate(y, p2, float(v2_cfg["decision_threshold_busy_probability"]))
    yhat2 = (p2 >= float(v2_cfg["decision_threshold_busy_probability"])).astype(np.int32)
    OUT.mkdir(parents=True, exist_ok=True)

    error_path = OUT / "full_test_v2_errors.csv"
    with error_path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["crop_path", "actual", "predicted", "busy_probability", "threshold",
                  "parking_space_id", "camera_or_lot_id", "recording_date_or_session", "original_image"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        threshold = float(v2_cfg["decision_threshold_busy_probability"])
        for i, row in enumerate(rows):
            if yhat2[i] != y[i]:
                writer.writerow({"crop_path": row["crop_path"], "actual": row["class_label"],
                    "predicted": "Busy" if yhat2[i] == 1 else "Free", "busy_probability": float(p2[i]),
                    "threshold": threshold, "parking_space_id": row.get("parking_space_id", ""),
                    "camera_or_lot_id": row.get("camera_or_lot_id", ""),
                    "recording_date_or_session": row.get("recording_date_or_session", ""),
                    "original_image": row.get("original_image", "")})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metrics, title in ((axes[0], m1, "Baseline V1 — full Test"), (axes[1], m2, "V2 — full Test")):
        cm = np.asarray(metrics["confusion_matrix"]["rows_actual_columns_predicted"])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Free", "Busy"])
        ax.set_yticks([0, 1], labels=["Free", "Busy"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, f"{value:,}", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(OUT / "full_test_confusion_matrices.png", dpi=160)
    plt.close(fig)

    hashes_after = {"baseline": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                    "v2": hashlib.sha256(v2_path.read_bytes()).hexdigest()}
    result = {"split": "fixed Test split", "images_evaluated": int(len(y)), "batch_size": BATCH_SIZE,
        "class_counts": {"Free": int(np.sum(y == 0)), "Busy": int(np.sum(y == 1))},
        "thresholds": {"baseline": float(baseline_cfg["decision_threshold_busy_probability"]),
                       "v2": float(v2_cfg["decision_threshold_busy_probability"]),
                       "v2_source": "fixed from Validation-only selection"},
        "baseline": {"metrics": m1, "inference_seconds": sec1, "images_per_second": len(y) / sec1},
        "v2": {"metrics": m2, "inference_seconds": sec2, "images_per_second": len(y) / sec2,
               "misclassified_count": int(np.sum(yhat2 != y)), "error_csv": str(error_path)},
        "total_wall_seconds": float(time.perf_counter() - started),
        "baseline_and_v2_hashes_before": hashes_before, "hashes_after": hashes_after,
        "models_unchanged": hashes_before == hashes_after,
        "test_used_for_threshold_tuning": False}
    write_json(OUT / "full_test_evaluation.json", result)
    fields = [
        ("accuracy", "Accuracy"), ("precision_busy", "Busy Precision"), ("recall_busy", "Busy Recall"),
        ("f1_busy", "Busy F1"), ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1"),
        ("false_free_rate", "False Free Rate"), ("false_busy_rate", "False Busy Rate"),
        ("roc_auc", "ROC-AUC"), ("pr_auc_average_precision", "PR-AUC / Average Precision")]
    lines = ["# Smart Parking — Full Test Set Evaluation", "",
        f"Evaluated all **{len(y):,}** valid crops from the fixed Test split (Free {int(np.sum(y==0)):,}; Busy {int(np.sum(y==1)):,}), batch size {BATCH_SIZE}.",
        "Thresholds were fixed before evaluation; the V2 threshold was selected on Validation only.", "",
        "| Metric | Baseline V1 | V2 | V2 − V1 |", "|---|---:|---:|---:|"]
    for key, label in fields:
        a, b = m1[key], m2[key]
        lines.append(f"| {label} | {a:.4%} | {b:.4%} | {(b-a)*100:+.2f} pp |")
    lines += ["", f"Baseline confusion matrix `[[TN, FP], [FN, TP]]`: `{m1['confusion_matrix']['rows_actual_columns_predicted']}`.",
        f"V2 confusion matrix `[[TN, FP], [FN, TP]]`: `{m2['confusion_matrix']['rows_actual_columns_predicted']}`.",
        f"V2 false-free errors: {m2['confusion_matrix']['fn_busy_as_free']:,}; false-busy errors: {m2['confusion_matrix']['fp_free_as_busy']:,}.",
        f"V1 inference: {sec1:.1f}s ({len(y)/sec1:.1f} images/s); V2 inference: {sec2:.1f}s ({len(y)/sec2:.1f} images/s); total wall time: {result['total_wall_seconds']:.1f}s.",
        "", "Misclassified V2 crop paths and metadata are in `full_test_v2_errors.csv`; inspect these crops before considering production use.",
        "The Test split has date grouping, but physical camera/stall identity overlap across dates cannot be ruled out.", ""]
    (ROOT / "outputs" / "v2_full_test_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
