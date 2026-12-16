"""Train an independent, efficient V2 CNN and choose its threshold on validation only."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil
import tensorflow as tf

from .common import ROOT, IMAGE_SIZE, CLASS_TO_INDEX, write_json

V2 = ROOT / "models" / "v2"
OUT = ROOT / "outputs" / "v2"
VAL_SEED = 21042


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def reservoir_by_class(split: str, cap: int, seed: int) -> list[dict]:
    """Bound memory by reservoir-sampling each class from the existing split CSV."""
    path = ROOT / "dataset" / "metadata" / f"{split}_split.csv"
    rng = random.Random(seed)
    reservoir = {"Free": [], "Busy": []}
    seen = Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            label = row.get("class_label")
            if label not in reservoir or row.get("extraction_status") != "success":
                continue
            seen[label] += 1
            bucket = reservoir[label]
            if len(bucket) < cap:
                bucket.append(row)
            else:
                index = rng.randrange(seen[label])
                if index < cap:
                    bucket[index] = row
    selected = reservoir["Free"] + reservoir["Busy"]
    rng.shuffle(selected)
    if not selected:
        raise RuntimeError(f"No usable rows found in {path}")
    return selected


def dataset(rows: list[dict], batch: int, training: bool, seed: int):
    paths = [str(ROOT / row["crop_path"]) for row in rows]
    labels = np.asarray([CLASS_TO_INDEX[row["class_label"]] for row in rows], dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(paths), 24000), seed=seed, reshuffle_each_iteration=True)

    def decode(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_jpeg(raw, channels=3)
        image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
        return tf.cast(image, tf.float32), label

    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=not training)
    if training:
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.025, seed=seed + 1),
            tf.keras.layers.RandomTranslation(0.04, 0.04, seed=seed + 2),
            tf.keras.layers.RandomZoom(0.07, seed=seed + 3),
            tf.keras.layers.RandomContrast(0.12, seed=seed + 4),
            tf.keras.layers.RandomBrightness(0.10, value_range=(0, 255), seed=seed + 5),
        ], name="v2_train_augmentation")
        ds = ds.map(lambda image, label: (aug(image, training=True), label),
                    num_parallel_calls=tf.data.AUTOTUNE, deterministic=False)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def residual_conv_block(x, filters: int, stride: int, dropout: float):
    shortcut = x
    y = tf.keras.layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    y = tf.keras.layers.BatchNormalization()(y)
    y = tf.keras.layers.ReLU()(y)
    y = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
    y = tf.keras.layers.BatchNormalization()(y)
    if stride != 1 or int(shortcut.shape[-1]) != filters:
        shortcut = tf.keras.layers.Conv2D(filters, 1, strides=stride, padding="same", use_bias=False)(shortcut)
        shortcut = tf.keras.layers.BatchNormalization()(shortcut)
    y = tf.keras.layers.Add()([y, shortcut])
    y = tf.keras.layers.ReLU()(y)
    if dropout:
        y = tf.keras.layers.SpatialDropout2D(dropout)(y)
    return y


def build_model(learning_rate: float):
    inputs = tf.keras.Input((*IMAGE_SIZE, 3), name="rgb_pixels_0_255")
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="v2_rescale_0_1")(inputs)
    x = tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    for filters, stride, drop in ((24, 2, 0.03), (32, 2, 0.05), (48, 2, 0.08),
                                  (64, 2, 0.10), (96, 1, 0.12)):
        x = residual_conv_block(x, filters, stride, drop)
    x = tf.keras.layers.GlobalAveragePooling2D(name="v2_global_average_pooling")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="busy_probability")(x)
    model = tf.keras.Model(inputs, outputs, name="smart_parking_v2_compact_residual_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss=tf.keras.losses.BinaryCrossentropy(),
                  metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                           tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.Recall(name="recall"),
                           tf.keras.metrics.AUC(name="auc")])
    return model


def calculate_metrics(y_true, p_busy, threshold):
    y_pred = (p_busy >= threshold).astype(np.int32)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    free_count, busy_count = tn + fp, fn + tp
    precision_busy = tp / max(1, tp + fp)
    recall_busy = tp / max(1, busy_count)
    precision_free = tn / max(1, tn + fn)
    recall_free = tn / max(1, free_count)
    f1_busy = 2 * precision_busy * recall_busy / max(1e-12, precision_busy + recall_busy)
    f1_free = 2 * precision_free * recall_free / max(1e-12, precision_free + recall_free)
    accuracy = (tn + tp) / max(1, tn + fp + fn + tp)
    macro_f1 = (f1_free + f1_busy) / 2
    return {"threshold": float(threshold), "accuracy": accuracy,
            "precision_busy": precision_busy, "recall_busy": recall_busy,
            "f1_busy": f1_busy, "f1_free": f1_free, "macro_f1": macro_f1,
            "false_free_rate": fn / max(1, busy_count),
            "false_busy_rate": fp / max(1, free_count),
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "counts": {"free": free_count, "busy": busy_count, "tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def select_threshold(y, probs):
    candidates = np.unique(np.r_[np.linspace(0.01, 0.99, 197), probs])
    rows = [calculate_metrics(y, probs, float(t)) for t in candidates]
    full_target = [m for m in rows if m["recall_busy"] >= 0.97 and
                   m["false_busy_rate"] < 0.10 and m["false_free_rate"] < 0.03]
    recall_target = [m for m in rows if m["recall_busy"] >= 0.97]
    if full_target:
        chosen = max(full_target, key=lambda m: (m["macro_f1"], m["accuracy"], m["f1_busy"]))
        rationale = "All three validation targets were met; selected the threshold with highest Macro F1, then accuracy."
    elif recall_target:
        chosen = max(recall_target, key=lambda m: (m["macro_f1"], m["accuracy"], -m["false_busy_rate"]))
        rationale = "Not all targets were simultaneously achievable; among thresholds meeting Busy Recall >= 97%, selected highest Macro F1, then accuracy."
    else:
        chosen = max(rows, key=lambda m: (m["recall_busy"], m["macro_f1"], m["accuracy"]))
        rationale = "Busy Recall >= 97% was unavailable on validation; selected highest Busy Recall, then Macro F1 and accuracy."
    return chosen, rationale, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-per-class", type=int, default=16000,
                        help="Reproducible cap per class from the fixed training split; 0 uses every training crop")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    V2.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    env = {"gpu": [d.name for d in tf.config.list_physical_devices("GPU")],
           "cpu_count": os.cpu_count(), "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 2),
           "ram_available_gb": round(psutil.virtual_memory().available / 1e9, 2),
           "tensorflow": tf.__version__, "python": sys.version}
    train_rows = reservoir_by_class("train", args.max_per_class if args.max_per_class else 10**12, args.seed)
    val_rows = reservoir_by_class("validation", 2500, VAL_SEED)
    train_counts = dict(Counter(r["class_label"] for r in train_rows))
    val_counts = dict(Counter(r["class_label"] for r in val_rows))
    train_ds = dataset(train_rows, args.batch_size, True, args.seed)
    val_ds = dataset(val_rows, args.batch_size, False, args.seed)
    model_path = V2 / "smart_parking_v2_best.keras"
    hist_path = OUT / "training_history.json"
    existing_history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {}
    initial_epoch = len(existing_history.get("loss", [])) if args.resume else 0
    model = tf.keras.models.load_model(model_path) if args.resume and model_path.exists() else build_model(3e-4)
    history_data = existing_history if args.resume else {}
    previous_best_val_loss = min(history_data.get("val_loss", []), default=None)

    def persist_epoch(epoch, logs=None):
        for key, value in (logs or {}).items():
            history_data.setdefault(key, []).append(float(value))
        history_data.setdefault("batch_size_by_epoch", []).append(int(args.batch_size))
        history_data.setdefault("max_train_per_class_by_epoch", []).append(int(args.max_per_class))
        write_json(hist_path, history_data)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss", mode="min", save_best_only=True,
            initial_value_threshold=previous_best_val_loss, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=4, min_delta=0.001,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.35, patience=2,
                                             min_lr=1e-6, verbose=1),
        tf.keras.callbacks.LambdaCallback(on_epoch_end=persist_epoch),
    ]
    started = time.perf_counter()
    if initial_epoch < args.epochs:
        model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, initial_epoch=initial_epoch,
                  callbacks=callbacks, verbose=2)
    model = tf.keras.models.load_model(model_path)
    y_val = np.asarray([CLASS_TO_INDEX[r["class_label"]] for r in val_rows], dtype=np.int32)
    p_val = model.predict(dataset(val_rows, args.batch_size, False, args.seed), verbose=0).reshape(-1)
    selected, rationale, scan = select_threshold(y_val, p_val)
    with (OUT / "validation_threshold_scan.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(scan[0].keys()))
        writer.writeheader()
        for row in scan:
            writer.writerow(row)
    val_report = {"threshold_selection": rationale, "selected_validation_metrics": selected,
        "targets": {"busy_recall_at_least": 0.97, "false_busy_rate_below": 0.10, "false_free_rate_below": 0.03},
        "all_targets_met": selected["recall_busy"] >= 0.97 and selected["false_busy_rate"] < 0.10 and selected["false_free_rate"] < 0.03,
        "validation_samples": len(val_rows), "validation_class_counts": val_counts,
        "validation_sample_seed": VAL_SEED, "threshold_candidates": len(scan)}
    write_json(OUT / "validation_results.json", val_report)
    config = {"class_mapping": CLASS_TO_INDEX, "image_size": list(IMAGE_SIZE), "color_mode": "RGB",
        "input_pixel_range": "0..255 float32", "preprocessing": "embedded Rescaling(1/255); tf.image.resize antialias=True",
        "decision_threshold_busy_probability": float(selected["threshold"]),
        "threshold_rationale": rationale, "selected_architecture": "v2_residual_conv2d_cnn",
        "model_version": "2.0.0", "model_file": "smart_parking_v2_best.keras",
        "architecture_note": "Compact residual CNN using oneDNN-friendly Conv2D blocks; trained from scratch.",
        "training_configuration": {"seed": args.seed, "epochs_requested": args.epochs,
            "epochs_completed": len(history_data.get("loss", [])), "batch_size_by_epoch": history_data.get("batch_size_by_epoch", []),
            "max_train_per_class_by_epoch": history_data.get("max_train_per_class_by_epoch", []),
            "sample_schedule_note": "Epoch 1 used 16,000/class and epoch 2 used 8,000/class from the fixed Train split. The following epoch exceeded practical CPU runtime without completing, so no incomplete-epoch metrics are included.",
            "max_train_per_class": args.max_per_class, "train_class_counts": train_counts,
            "validation_cap_per_class": 2500, "validation_class_counts": val_counts,
            "validation_seed": VAL_SEED, "loss": "BinaryCrossentropy", "optimizer": "Adam",
            "initial_learning_rate": 3e-4, "augmentation_training_only": ["horizontal flip", "rotation 0.025", "translation 0.04", "zoom 0.07", "contrast 0.12", "brightness 0.10"],
            "checkpoint_monitor": "val_loss", "early_stopping_patience": 4,
            "reduce_lr_patience": 2, "device": env},
        "mobilenet_v2": {"attempted": False, "reason": "No local ImageNet weights found; external weight download had already failed with network policy error WinError 10013."},
        "confidence_note": "Selected-class sigmoid score; not necessarily calibrated."}
    write_json(V2 / "model_config.json", config)
    write_json(OUT / "training_environment.json", env)
    write_json(OUT / "training_data_summary.json", {"train_samples": len(train_rows), "train_class_counts": train_counts,
        "validation_samples": len(val_rows), "validation_class_counts": val_counts,
        "max_train_per_class_by_epoch": history_data.get("max_train_per_class_by_epoch", []),
        "fixed_split_source": "dataset/metadata/train_split.csv and validation_split.csv"})
    print(json.dumps({"epochs_completed": len(history_data.get("loss", [])),
        "selected_threshold": selected["threshold"], "validation": selected,
        "all_targets_met": val_report["all_targets_met"], "training_seconds": time.perf_counter() - started,
        "train_counts": train_counts, "val_counts": val_counts, "model": str(model_path)}, indent=2))


if __name__ == "__main__":
    main()
