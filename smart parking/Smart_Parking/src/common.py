from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
IMAGE_SIZE = (224, 224)
CLASS_TO_INDEX = {"Free": 0, "Busy": 1}
COCO_TO_CLASS = {1: "Free", 2: "Busy"}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
