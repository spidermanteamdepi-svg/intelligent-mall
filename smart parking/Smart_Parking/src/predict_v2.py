"""V2-compatible inference without changing the baseline predict_parking API."""
from __future__ import annotations

import json
from pathlib import Path
from threading import Lock

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
_MODEL = None
_CONFIG = None
_LOCK = Lock()


def _load():
    global _MODEL, _CONFIG
    if _MODEL is None:
        with _LOCK:
            if _MODEL is None:
                config_path = ROOT / "models" / "v2" / "model_config.json"
                model_path = ROOT / "models" / "v2" / "smart_parking_v2_best.keras"
                if not config_path.is_file() or not model_path.is_file():
                    raise FileNotFoundError("V2 model/config missing; run src.train_v2 first.")
                _CONFIG = json.loads(config_path.read_text(encoding="utf-8"))
                _MODEL = tf.keras.models.load_model(model_path)
    return _MODEL, _CONFIG


def predict_parking(image_path, parking_space_id=None):
    """Classify one individual parking-space crop using the V2 model."""
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Parking-space image does not exist: {path}")
    try:
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Could not read a supported image from {path}") from exc
    model, config = _load()
    size = tuple(int(v) for v in config["image_size"])
    pixels = tf.image.resize(pixels, size, antialias=True).numpy().astype(np.float32)
    p_busy = float(model(np.expand_dims(pixels, 0), training=False).numpy().reshape(-1)[0])
    threshold = float(config["decision_threshold_busy_probability"])
    index_to_class = {int(index): label for label, index in config["class_mapping"].items()}
    if set(index_to_class) != {0, 1}:
        raise ValueError("V2 config must define binary class indices 0 and 1")
    status = index_to_class[1] if p_busy >= threshold else index_to_class[0]
    confidence = p_busy if status == index_to_class[1] else 1.0 - p_busy
    return {"parking_space_id": None if parking_space_id is None else str(parking_space_id),
            "status": status, "confidence": float(confidence), "available": bool(status == "Free")}


__all__ = ["predict_parking"]
