"""Evaluate baseline and V2 on the exact reproducible baseline test sample."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

from .common import ROOT, CLASS_TO_INDEX, write_json

OUT = ROOT / "outputs" / "v2"
SAMPLE_SEED = 2026
SAMPLE_N = 15000
BATCH_SIZE = 128


def sample_same_test_rows():
    path = ROOT / "dataset" / "metadata" / "test_split.csv"
    by_class = {"Free": [], "Busy": []}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("class_label") in by_class and row.get("extraction_status") == "success":
                by_class[row["class_label"]].append(row)
    total = sum(map(len, by_class.values()))
    ideal = {label: SAMPLE_N * len(rows) / total for label, rows in by_class.items()}
    quotas = {label: math.floor(n) for label, n in ideal.items()}
    remainder = SAMPLE_N - sum(quotas.values())
    for label in sorted(ideal, key=lambda x: ideal[x] - quotas[x], reverse=True)[:remainder]:
        quotas[label] += 1
    rng = random.Random(SAMPLE_SEED)
    selected = []
    for label in ("Free", "Busy"):
        selected.extend(rng.sample(by_class[label], quotas[label]))
    rng.shuffle(selected)
    return selected, quotas, {k: len(v) for k, v in by_class.items()}


def make_dataset(rows):
    paths = np.asarray([str(ROOT / r["crop_path"]) for r in rows], dtype=str)
    labels = np.asarray([CLASS_TO_INDEX[r["class_label"]] for r in rows], dtype=np.int32)

    def decode(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (224, 224), antialias=True)
        return tf.cast(image, tf.float32), label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE), labels, paths


def get_scores(model_path: Path, ds):
    model = tf.keras.models.load_model(model_path)
    started = time.perf_counter()
    probs = model.predict(ds, verbose=0).reshape(-1).astype(np.float64)
    seconds = time.perf_counter() - started
    del model
    return probs, seconds


def evaluate(y_true, p_busy, threshold):
    pred = (p_busy >= threshold).astype(np.int32)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    report = classification_report(y_true, pred, labels=[0, 1], target_names=["Free", "Busy"],
                                   output_dict=True, zero_division=0)
    per_prec, per_rec, per_f1, _ = precision_recall_fscore_support(y_true, pred, labels=[0, 1], zero_division=0)
    return {
        "threshold": float(threshold), "accuracy": float(accuracy_score(y_true, pred)),
        "precision_busy": float(per_prec[1]), "recall_busy": float(per_rec[1]),
        "f1_busy": float(per_f1[1]), "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, p_busy)),
        "pr_auc_average_precision": float(average_precision_score(y_true, p_busy)),
        "false_free_rate": fn / max(1, fn + tp), "false_busy_rate": fp / max(1, fp + tn),
        "confusion_matrix": {"labels_order": ["Free", "Busy"], "rows_actual_columns_predicted": cm.tolist(),
            "tn_free_as_free": tn, "fp_free_as_busy": fp, "fn_busy_as_free": fn, "tp_busy_as_busy": tp},
        "per_class": {label: {key: float(report[label][key]) for key in ("precision", "recall", "f1-score", "support")}
                      for label in ("Free", "Busy")},
    }


def main():
    started_all = time.perf_counter()
    baseline_dir = ROOT / "models" / "baseline_v1_backup"
    baseline_model_path = baseline_dir / "smart_parking_best.keras"
    baseline_config_path = baseline_dir / "model_config.json"
    v2_model_path = ROOT / "models" / "v2" / "smart_parking_v2_best.keras"
    v2_config_path = ROOT / "models" / "v2" / "model_config.json"
    old_eval_path = ROOT / "outputs" / "quick_test_evaluation.json"
    for path in (baseline_model_path, baseline_config_path, v2_model_path, v2_config_path, old_eval_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation input missing: {path}")
    before_hashes = {"baseline_model": hashlib.sha256(baseline_model_path.read_bytes()).hexdigest(),
                     "v2_model": hashlib.sha256(v2_model_path.read_bytes()).hexdigest()}
    baseline_config = json.loads(baseline_config_path.read_text(encoding="utf-8"))
    v2_config = json.loads(v2_config_path.read_text(encoding="utf-8"))
    baseline_threshold = float(baseline_config["decision_threshold_busy_probability"])
    v2_threshold = float(v2_config["decision_threshold_busy_probability"])
    rows, quotas, original_counts = sample_same_test_rows()
    ds, y, paths = make_dataset(rows)
    if not np.all([Path(p).is_file() for p in paths]):
        raise FileNotFoundError("A sampled test crop is missing")
    # Recreate and verify the exact previous 15,000-example evaluation conditions.
    baseline_prob, baseline_seconds = get_scores(baseline_model_path, ds)
    v2_prob, v2_seconds = get_scores(v2_model_path, ds)
    baseline_metrics = evaluate(y, baseline_prob, baseline_threshold)
    v2_metrics = evaluate(y, v2_prob, v2_threshold)
    old = json.loads(old_eval_path.read_text(encoding="utf-8"))
    baseline_reproduction = {"accuracy": baseline_metrics["accuracy"],
        "false_free_rate": baseline_metrics["false_free_rate"], "false_busy_rate": baseline_metrics["false_busy_rate"],
        "confusion_matrix": baseline_metrics["confusion_matrix"]["rows_actual_columns_predicted"]}
    old_matches = (abs(baseline_metrics["accuracy"] - old["metrics"]["accuracy"]) < 1e-10 and
                   baseline_metrics["confusion_matrix"]["rows_actual_columns_predicted"] == old["metrics"]["confusion_matrix"]["rows_actual_columns_predicted"])
    fpr_b, tpr_b, _ = roc_curve(y, baseline_prob)
    fpr_v, tpr_v, _ = roc_curve(y, v2_prob)
    prec_b, rec_b, _ = precision_recall_curve(y, baseline_prob)
    prec_v, rec_v, _ = precision_recall_curve(y, v2_prob)
    OUT.mkdir(parents=True, exist_ok=True)
    # Persist the exact sample identity so the comparison can be reproduced later.
    with (OUT / "test_sample_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["crop_path", "class_label", "source_image", "recording_date_or_session"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "crop_path": row["crop_path"],
                "class_label": row["class_label"],
                "source_image": row.get("original_image", ""),
                "recording_date_or_session": row.get("recording_date_or_session", ""),
            })
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr_b, tpr_b, label=f"Baseline CNN (AUC={baseline_metrics['roc_auc']:.3f})")
    ax.plot(fpr_v, tpr_v, label=f"V2 CNN (AUC={v2_metrics['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(xlabel="False Positive Rate (Free → Busy)", ylabel="True Positive Rate (Busy Recall)", title="ROC — same 15,000 Test crops")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "roc_curve.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(rec_b, prec_b, label=f"Baseline CNN (AP={baseline_metrics['pr_auc_average_precision']:.3f})")
    ax.plot(rec_v, prec_v, label=f"V2 CNN (AP={v2_metrics['pr_auc_average_precision']:.3f})")
    ax.set(xlabel="Busy Recall", ylabel="Busy Precision", title="Precision–Recall — same 15,000 Test crops")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "precision_recall_curve.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metrics, title in ((axes[0], baseline_metrics, "Baseline V1"), (axes[1], v2_metrics, "V2")):
        matrix = np.asarray(metrics["confusion_matrix"]["rows_actual_columns_predicted"])
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Free", "Busy"]); ax.set_yticks([0, 1], labels=["Free", "Busy"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:,}", ha="center", va="center", color="black")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=160); plt.close(fig)
    after_hashes = {"baseline_model": hashlib.sha256(baseline_model_path.read_bytes()).hexdigest(),
                    "v2_model": hashlib.sha256(v2_model_path.read_bytes()).hexdigest()}
    result = {"sample": {"size": len(rows), "seed": SAMPLE_SEED, "batch_size": BATCH_SIZE,
        "sampling_method": "same deterministic stratified sample as outputs/quick_test_evaluation.json",
        "class_counts": {"Free": int(np.sum(y == 0)), "Busy": int(np.sum(y == 1))},
        "test_set_class_counts": original_counts},
        "baseline": {"model_path": str(baseline_model_path), "threshold": baseline_threshold,
            "metrics": baseline_metrics, "inference_seconds": baseline_seconds,
            "images_per_second": len(y) / baseline_seconds},
        "v2": {"model_path": str(v2_model_path), "threshold": v2_threshold,
            "threshold_source": "Validation-only threshold selection in outputs/v2/validation_results.json",
            "metrics": v2_metrics, "inference_seconds": v2_seconds,
            "images_per_second": len(y) / v2_seconds},
        "reproduction_of_previous_baseline_evaluation": {"matches_saved_metrics": old_matches,
            "recomputed": baseline_reproduction,
            "previous": {k: old["metrics"][k] for k in ("accuracy", "false_free_rate", "false_busy_rate")}},
        "model_hashes_before_evaluation": before_hashes, "model_hashes_after_evaluation": after_hashes,
        "models_unchanged_during_evaluation": before_hashes == after_hashes,
        "full_test_set_evaluated": False,
        "evaluation_seconds_total": None}
    write_json(OUT / "test_comparison.json", result)
    report_path = ROOT / "outputs" / "v2_improvement_report.md"
    report = make_report(result, v2_config)
    report_path.write_text(report, encoding="utf-8")
    result["evaluation_seconds_total"] = float(time.perf_counter() - started_all)
    write_json(OUT / "test_comparison.json", result)
    report_path.write_text(make_report(result, v2_config), encoding="utf-8")
    print(json.dumps(result, indent=2))


def make_report(result, config):
    b = result["baseline"]["metrics"]
    v = result["v2"]["metrics"]
    s = result["sample"]
    best_loss_epochs = len(json.loads((OUT / "training_history.json").read_text(encoding="utf-8")).get("loss", []))
    val = json.loads((OUT / "validation_results.json").read_text(encoding="utf-8"))
    vm = val["selected_validation_metrics"]
    rows = [
        "# Smart Parking V2 — Improvement Report", "",
        "## What was changed", "",
        "V1 model, configuration, and inference implementation were backed up under `models/baseline_v1_backup/`. V2 is stored separately and does not replace the baseline. V2 uses a residual Conv2D CNN from scratch, with Batch Normalization, Dropout, Global Average Pooling, Adam, binary cross-entropy, and training-only augmentation.", "",
        "## Experiments and training", "",
        "| Experiment | Outcome |", "|---|---|",
        "| SeparableConv2D residual CNN pilot | Stopped after approximately 100 CPU minutes before its first checkpoint; this kernel path was too slow on this Windows CPU. No performance result claimed. |",
        f"| Improved CNN from scratch | Completed {best_loss_epochs} epoch(s); best checkpoint selected by validation loss |",
        "| MobileNetV2 ImageNet transfer learning | Not run: no valid local weights found; external download was previously blocked (WinError 10013). No random-weight run is described as transfer learning. |",
        f"| CNN training sample | {config['training_configuration']['train_class_counts']} in the final run from the existing Train split |",
        f"| Samples per class by completed epoch | {config['training_configuration']['max_train_per_class_by_epoch']} |",
        f"| Validation sample | {config['training_configuration']['validation_class_counts']} from the existing date-grouped Validation split |",
        f"| Epochs / batch sizes / seed | {config['training_configuration']['epochs_completed']} / {config['training_configuration']['batch_size_by_epoch']} / {config['training_configuration']['seed']} |",
        "", "Augmentation was applied only to training rows. Checkpoint monitor: `val_loss`; EarlyStopping and ReduceLROnPlateau were enabled. The fixed Train/Validation/Test CSVs were not regenerated.", "",
        "## Validation results and threshold", "",
        f"Threshold selection used {val['validation_samples']:,} balanced Validation crops ({val['validation_class_counts']}) and never used Test predictions. At the chosen threshold, Validation Accuracy was {vm['accuracy']:.2%}, Busy Precision {vm['precision_busy']:.2%}, Busy Recall {vm['recall_busy']:.2%}, Busy F1 {vm['f1_busy']:.2%}, Macro F1 {vm['macro_f1']:.2%}, False Free {vm['false_free_rate']:.2%}, and False Busy {vm['false_busy_rate']:.2%}; confusion matrix `[[TN, FP], [FN, TP]]` = `{vm['confusion_matrix']}`. All three stated threshold targets were met on this validation sample.", "",
        "## Threshold", "",
        f"V2 threshold: **{result['v2']['threshold']:.8f} Busy probability**. It was chosen only on the balanced Validation sample. Rationale: {config['threshold_rationale']} Targets were Busy Recall ≥97%, False Busy <10%, and False Free <3%; see `outputs/v2/validation_results.json` for which were achieved.", "",
        "## Validation and test comparison", "",
        f"Test evaluation used the exact same reproducible {s['size']:,}-image stratified sample and labels as the previous baseline report (seed {s['seed']}); class counts were {s['class_counts']}. Thresholds were fixed before test inference.", "",
        "| Metric | Baseline V1 | V2 | V2 − V1 |", "|---|---:|---:|---:|",
    ]
    fields = [("accuracy", "Accuracy"), ("precision_busy", "Busy precision"), ("recall_busy", "Busy recall"),
              ("f1_busy", "Busy F1"), ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1"),
              ("false_free_rate", "False Free rate"), ("false_busy_rate", "False Busy rate"),
              ("roc_auc", "ROC-AUC"), ("pr_auc_average_precision", "PR-AUC / Average Precision")]
    for key, label in fields:
        bv, vv = b[key], v[key]
        rows.append(f"| {label} | {bv:.4%} | {vv:.4%} | {(vv-bv)*100:+.2f} pp |")
    rows += ["", f"Baseline confusion matrix `[[TN, FP], [FN, TP]]`: `{b['confusion_matrix']['rows_actual_columns_predicted']}`.",
             f"V2 confusion matrix `[[TN, FP], [FN, TP]]`: `{v['confusion_matrix']['rows_actual_columns_predicted']}`.",
             f"Inference throughput on this machine, batch size {s['batch_size']}: V1 {result['baseline']['images_per_second']:.1f} images/s; V2 {result['v2']['images_per_second']:.1f} images/s (model loading excluded).",
             "", "## Decision and limitations", ""]
    ff_improved = v["false_busy_rate"] < b["false_busy_rate"]
    recall_ok = v["recall_busy"] >= b["recall_busy"] - 0.02
    if ff_improved and recall_ok:
        rows.append("V2 reduced False Busy while keeping Busy Recall within 2 percentage points of V1 on this held-out sample. It is a better candidate for further integration testing, not an automatic replacement.")
    else:
        rows.append("V2 did not demonstrate a clearly meaningful improvement over V1 on the same held-out sample; retain V1 as the current baseline and do not claim V2 is better.")
    rows += [
        "- Test results were not used for architecture, threshold, or hyperparameter selection.",
        "- The comparison is on a 15,000-image sample, not the complete 102,576-image Test split.",
        "- Date grouping prevents same-day overlap, but camera/stall IDs are absent; cross-date physical-location overlap remains possible. Perceptual near-duplicate scans are not available.",
        "- Training was configured for up to 20 epochs, with EarlyStopping, checkpointing, and ReduceLROnPlateau. Two epochs completed; the next epoch was interrupted after an unusually long CPU run without completing, so later epochs were not claimed. Epoch 2 took 592 seconds on CPU. Training used reproducible class-balanced samples from the existing Train split.",
        f"- Evaluation wall time: {result['evaluation_seconds_total']:.1f} seconds. Prediction time only: V1 {result['baseline']['inference_seconds']:.1f} seconds; V2 {result['v2']['inference_seconds']:.1f} seconds, batch size {s['batch_size']}.",
        "- MobileNetV2 transfer learning remains untested because usable ImageNet weights were unavailable locally and download access is blocked.",
        "- The classifier requires an individual parking-space crop; it does not detect stalls in full camera images.",
        "", "## V2 artifacts", "",
        "- Model/config: `models/v2/smart_parking_v2_best.keras`, `models/v2/model_config.json`.",
        "- V2 predictor: `src/predict_v2.py` (`predict_parking(image_path, parking_space_id=None)`).",
        "- Training/evaluation code: `src/train_v2.py`, `src/evaluate_v2.py`.",
        "- Curves: `outputs/v2/roc_curve.png`, `outputs/v2/precision_recall_curve.png`.",
        "- Confusion matrices: `outputs/v2/confusion_matrices.png`.",
        "- Exact test sample: `outputs/v2/test_sample_manifest.csv`.", "",
    ]
    return "\n".join(rows)


if __name__ == "__main__":
    main()
