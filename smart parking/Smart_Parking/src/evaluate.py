from __future__ import annotations

import json
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, roc_auc_score
from PIL import Image, ImageDraw

from .common import ROOT, write_json


def main():
    pred_file = ROOT / "outputs" / "test_predictions.npz"
    if not pred_file.exists():
        raise FileNotFoundError("Run src.train first; test predictions are unavailable.")
    config = json.loads((ROOT / "models" / "model_config.json").read_text(encoding="utf-8"))
    threshold = float(config["decision_threshold_busy_probability"])
    data = np.load(pred_file)
    y, p = data["y"], data["p"]
    paths = data["paths"] if "paths" in data else np.array([""] * len(y))
    pred = (p >= threshold).astype(int)
    report = classification_report(y, pred, labels=[0, 1], target_names=["Free", "Busy"], output_dict=True, zero_division=0)
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = None
    tn, fp, fn, tp = (int(x) for x in [np.sum((y == 0) & (pred == 0)), np.sum((y == 0) & (pred == 1)), np.sum((y == 1) & (pred == 0)), np.sum((y == 1) & (pred == 1))])
    result = {"accuracy": float(np.mean(y == pred)), "classification_report": report,
        "confusion_matrix_labels": ["Free", "Busy"], "confusion_matrix": [[tn, fp], [fn, tp]],
        "false_free_count": fn, "false_busy_count": fp,
        "false_free_rate_busy": fn / max(1, fn + tp), "false_busy_rate_free": fp / max(1, fp + tn),
        "roc_auc": auc, "threshold": threshold, "test_sample_count": int(len(y))}
    write_json(ROOT / "outputs" / "evaluation_report.json", result)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(np.array([[tn, fp], [fn, tp]]), display_labels=["Free", "Busy"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Test confusion matrix")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    histories = {}
    for name in ("cnn", "mobilenet_v2"):
        pth = ROOT / "outputs" / f"{name}_history.json"
        if pth.exists():
            histories[name] = json.loads(pth.read_text(encoding="utf-8"))
    if histories:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for name, hist in histories.items():
            axes[0].plot(hist.get("loss", []), label=f"{name} train")
            axes[0].plot(hist.get("val_loss", []), linestyle="--", label=f"{name} val")
            axes[1].plot(hist.get("accuracy", []), label=f"{name} train")
            axes[1].plot(hist.get("val_accuracy", []), linestyle="--", label=f"{name} val")
        axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
        axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()
        fig.tight_layout(); fig.savefig(ROOT / "outputs" / "training_history.png", dpi=160); plt.close(fig)
    sample_dir = ROOT / "outputs" / "sample_predictions"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = np.linspace(0, max(0, len(y) - 1), min(12, len(y)), dtype=int)
    with (sample_dir / "sample_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["crop_path", "actual", "predicted", "busy_probability", "correct"])
        writer.writeheader()
        for index in sample_ids:
            actual = "Busy" if y[index] else "Free"
            predicted = "Busy" if pred[index] else "Free"
            source = ROOT / str(paths[index]) if paths[index] else None
            if source and source.exists():
                with Image.open(source) as im:
                    im = im.convert("RGB").resize((320, 260))
                    draw = ImageDraw.Draw(im)
                    draw.rectangle((0, 0, 320, 42), fill="white")
                    draw.text((6, 6), f"Actual: {actual} | Pred: {predicted} | pBusy={p[index]:.3f}", fill="black")
                    im.save(sample_dir / f"sample_{int(index):04d}.jpg", quality=90)
            writer.writerow({"crop_path": str(paths[index]), "actual": actual, "predicted": predicted,
                             "busy_probability": float(p[index]), "correct": bool(actual == predicted)})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
