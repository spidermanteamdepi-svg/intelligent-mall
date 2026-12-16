from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import psutil

from .common import ROOT, IMAGE_SIZE, CLASS_TO_INDEX, write_json


def set_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def load_rows(part: str, limit_per_class: int, seed: int) -> list[dict]:
    path = ROOT / "dataset" / "metadata" / f"{part}_split.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    rng = random.Random(seed)
    chosen = []
    for label in ("Free", "Busy"):
        group = [r for r in rows if r["class_label"] == label]
        rng.shuffle(group)
        chosen.extend(group[:limit_per_class] if limit_per_class > 0 else group)
    rng.shuffle(chosen)
    return chosen


def dataset(rows: list[dict], batch: int, training: bool, seed: int):
    paths = [str(ROOT / r["crop_path"]) for r in rows]
    labels = [CLASS_TO_INDEX[r["class_label"]] for r in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(rows), 20000), seed=seed, reshuffle_each_iteration=True)
    def decode(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_jpeg(raw, channels=3)
        image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
        image = tf.cast(image, tf.float32)
        return image, tf.cast(label, tf.float32)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=not training)
    if training:
        augment = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.035),
            tf.keras.layers.RandomZoom(0.08),
            tf.keras.layers.RandomContrast(0.12),
        ], name="training_augmentation")
        ds = ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def cnn_model():
    inp = tf.keras.Input((224, 224, 3), name="rgb_0_255")
    x = tf.keras.layers.Rescaling(1.0 / 255)(inp)
    for filters in (32, 64, 128, 192):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        if filters >= 128:
            x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="busy_probability")(x)
    model = tf.keras.Model(inp, out, name="custom_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")])
    return model


def mobilenet_model(weights: str | None):
    inp = tf.keras.Input((224, 224, 3), name="rgb_0_255")
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(inp)
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False,
        weights=weights, alpha=1.0)
    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="busy_probability")(x)
    model = tf.keras.Model(inp, out, name="mobilenet_v2_transfer")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")])
    return model


def fit_one(name: str, model, train_ds, val_ds, epochs: int, resume: bool = False):
    path = ROOT / "models" / f"{name}_best.keras"
    history_path = ROOT / "outputs" / f"{name}_history.json"
    history_data = {}
    initial_epoch = 0
    if resume and path.exists():
        model = tf.keras.models.load_model(path)
        if history_path.exists():
            history_data = json.loads(history_path.read_text(encoding="utf-8"))
            initial_epoch = len(history_data.get("loss", []))

    def save_epoch(epoch, logs=None):
        for key, value in (logs or {}).items():
            history_data.setdefault(key, []).append(float(value))
        write_json(history_path, history_data)

    if initial_epoch >= epochs:
        return model, history_data
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=1, min_lr=1e-6),
        tf.keras.callbacks.LambdaCallback(on_epoch_end=save_epoch),
    ]
    history = model.fit(train_ds, validation_data=val_ds, initial_epoch=initial_epoch, epochs=epochs, callbacks=callbacks, verbose=2)
    model = tf.keras.models.load_model(path)
    return model, history_data


def predict_probabilities(model, rows, batch):
    ds = dataset(rows, batch, False, 42)
    probs = model.predict(ds, verbose=0).reshape(-1)
    y = np.array([CLASS_TO_INDEX[r["class_label"]] for r in rows], dtype=np.int32)
    return y, probs


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {"threshold": float(threshold), "accuracy": (tn + tp) / max(1, tn + fp + fn + tp),
        "precision_busy": precision, "recall_busy": recall, "f1_busy": f1,
        "false_free_count": fn, "false_free_rate_busy": fn / max(1, fn + tp),
        "false_busy_count": fp, "false_busy_rate_free": fp / max(1, fp + tn),
        "confusion_matrix": [[tn, fp], [fn, tp]], "samples": len(y)}


def optimize_threshold(y, p):
    candidates = np.unique(np.r_[np.linspace(0.05, 0.95, 181), p])
    scored = [(metrics(y, p, float(t)), float(t)) for t in candidates]
    feasible = [m for m, t in scored if m["recall_busy"] >= 0.98 and m["accuracy"] >= 0.75]
    if feasible:
        # Meet both operational Busy recall and overall accuracy floors, then favor F1.
        selected = max(feasible, key=lambda m: (m["f1_busy"], m["precision_busy"], m["accuracy"]))
        rationale = "Highest Busy F1 among validation thresholds with at least 98% Busy recall and 75% overall accuracy."
    else:
        selected = max((m for m, _ in scored), key=lambda m: (m["f1_busy"], m["accuracy"], m["recall_busy"]))
        rationale = "No threshold met both floors; selected maximum Busy F1, then accuracy, then Busy recall."
    return selected, rationale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit-per-class", type=int, default=8000, help="0 uses all available examples per class")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Continue from a valid epoch checkpoint and saved history")
    args = parser.parse_args()
    ROOT.joinpath("models").mkdir(exist_ok=True)
    ROOT.joinpath("outputs").mkdir(exist_ok=True)
    ROOT.joinpath("logs").mkdir(exist_ok=True)
    set_seeds(args.seed)
    device = {"gpu": [d.name for d in tf.config.list_physical_devices("GPU")],
              "cpu_count": os.cpu_count(), "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 2),
              "ram_available_gb_at_start": round(psutil.virtual_memory().available / 1e9, 2),
              "python": sys.version, "tensorflow": tf.__version__}
    eval_limit = 2500
    rows = {s: load_rows(s, args.limit_per_class if s == "train" else eval_limit, args.seed + i)
            for i, s in enumerate(("train", "validation", "test"))}
    write_json(ROOT / "outputs" / "training_environment.json", device)
    train_ds = dataset(rows["train"], args.batch_size, True, args.seed)
    val_ds = dataset(rows["validation"], args.batch_size, False, args.seed)
    comparison = {}
    histories = {}
    mobilenet_initialization = "not attempted"
    for name in ("cnn", "mobilenet_v2"):
        checkpoint = ROOT / "models" / f"{name}_best.keras"
        history_file = ROOT / "outputs" / f"{name}_history.json"
        old_history = json.loads(history_file.read_text(encoding="utf-8")) if history_file.exists() else {}
        if checkpoint.exists() and history_file.exists() and len(old_history.get("loss", [])) >= args.epochs:
            model = tf.keras.models.load_model(checkpoint)
            history = old_history
            print(f"Reusing completed {name} checkpoint and recorded history")
            if name == "mobilenet_v2":
                mobilenet_initialization = "Random initialization; ImageNet weight download blocked by network policy"
        else:
            if name == "cnn":
                model = cnn_model()
            else:
                try:
                    model = mobilenet_model("imagenet")
                    mobilenet_initialization = "ImageNet pretrained weights"
                except Exception as exc:
                    print(f"ImageNet weights unavailable ({exc}); training MobileNetV2 with random initialization")
                    mobilenet_initialization = f"Random initialization; ImageNet weights unavailable: {type(exc).__name__}"
                    model = mobilenet_model(None)
            model, history = fit_one(name, model, train_ds, val_ds, args.epochs, resume=args.resume)
        y_val, p_val = predict_probabilities(model, rows["validation"], args.batch_size)
        threshold_metrics, rationale = optimize_threshold(y_val, p_val)
        comparison[name] = {"validation_at_0.5": metrics(y_val, p_val, .5),
                            "validation_at_selected_threshold": threshold_metrics,
                            "threshold_rationale": rationale, "val_loss_min": min(history.get("val_loss", [1e9]))}
        if name == "mobilenet_v2":
            comparison[name]["initialization"] = mobilenet_initialization
        histories[name] = history
    # Avoid an always-Busy trivial model: rank F1 and accuracy before recall.
    selected_name = max(comparison, key=lambda n: (
        comparison[n]["validation_at_selected_threshold"]["f1_busy"],
        comparison[n]["validation_at_selected_threshold"]["accuracy"],
        comparison[n]["validation_at_selected_threshold"]["recall_busy"],
        -comparison[n]["validation_at_selected_threshold"]["false_free_rate_busy"],
        -comparison[n]["val_loss_min"]))
    selected_model_path = ROOT / "models" / f"{selected_name}_best.keras"
    selected_model = tf.keras.models.load_model(selected_model_path)
    val_y, val_p = predict_probabilities(selected_model, rows["validation"], args.batch_size)
    threshold_metrics, rationale = optimize_threshold(val_y, val_p)
    threshold = threshold_metrics["threshold"]
    test_y, test_p = predict_probabilities(selected_model, rows["test"], args.batch_size)
    test_metrics = metrics(test_y, test_p, threshold)
    comparison["selected_model"] = selected_name
    comparison["decision"] = "Selected by validation Busy F1, overall accuracy, Busy recall, False Free rate, and validation loss, avoiding an all-Busy trivial classifier; test set not used for selection."
    comparison["models"] = {k: v for k, v in comparison.items() if k in ("cnn", "mobilenet_v2")}
    write_json(ROOT / "outputs" / "model_comparison.json", comparison)
    write_json(ROOT / "outputs" / "model_selection_report.json", {"selected_model": selected_name,
        "criterion": comparison["decision"], "validation": comparison["models"][selected_name]["validation_at_selected_threshold"],
        "threshold": threshold_metrics["threshold"], "threshold_rationale": rationale})
    write_json(ROOT / "outputs" / "evaluation_report.json", {"test": test_metrics, "validation_threshold_metrics": threshold_metrics,
        "threshold_rationale": rationale, "selected_model": selected_name,
        "test_scope": f"date-grouped untouched test partition, deterministically capped at {eval_limit:,} examples per class for CPU practicality"})
    config = {"class_mapping": CLASS_TO_INDEX, "image_size": list(IMAGE_SIZE), "color_mode": "RGB",
        "input_pixel_range": "0..255 float32", "preprocessing": "embedded in model: CNN Rescaling(1/255); MobileNetV2 Rescaling(1/127.5, offset=-1)",
        "decision_threshold_busy_probability": float(threshold), "threshold_rationale": rationale,
        "selected_architecture": selected_name, "model_version": "1.0.0",
        "mobilenet_v2_initialization": mobilenet_initialization,
        "training_configuration": {"seed": args.seed, "epochs_max": args.epochs,
          "cnn_epochs_completed": len(histories["cnn"].get("loss", [])),
          "mobilenet_v2_epochs_completed": len(histories["mobilenet_v2"].get("loss", [])), "batch_size": args.batch_size,
          "train_limit_per_class": args.limit_per_class, "validation_limit_per_class": eval_limit, "test_limit_per_class": eval_limit,
          "augmentation": ["horizontal flip", "small rotation", "zoom", "contrast"], "device": device},
        "dependencies": {"tensorflow": tf.__version__, "numpy": np.__version__},
        "model_file": "smart_parking_best.keras", "confidence_note": "Selected-class sigmoid score; not necessarily calibrated."}
    write_json(ROOT / "models" / "model_config.json", config)
    (ROOT / "models" / "smart_parking_best.keras").write_bytes(selected_model_path.read_bytes())
    np.savez_compressed(ROOT / "outputs" / "test_predictions.npz", y=test_y, p=test_p,
                        paths=np.array([r["crop_path"] for r in rows["test"]]))
    print(json.dumps({"selected": selected_name, "threshold": threshold, "test": test_metrics,
                      "comparison": {k: v["validation_at_selected_threshold"] for k, v in comparison["models"].items()}}, indent=2))


if __name__ == "__main__":
    main()
