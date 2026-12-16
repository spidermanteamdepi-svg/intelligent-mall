from __future__ import annotations

import collections
import csv
import hashlib
import json
import logging
import random
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .common import ROOT, WORKSPACE, COCO_TO_CLASS, write_json


def extract() -> dict:
    out = ROOT / "dataset"
    for label in ("Free", "Busy"):
        (out / "processed" / label).mkdir(parents=True, exist_ok=True)
    meta = out / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(filename=ROOT / "logs" / "extraction.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", force=True)
    fields = ["crop_filename", "crop_path", "original_image", "annotation_file", "parking_space_id",
              "camera_or_lot_id", "recording_date_or_session", "original_occupancy_label",
              "class_label", "bbox_x", "bbox_y", "bbox_width", "bbox_height", "extraction_status",
              "source_split", "source_image_id", "annotation_id"]
    stats = collections.Counter()
    seen_crop_keys = set()
    rows_path = meta / "extracted_samples.csv"
    with rows_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for split in ("train", "valid", "test"):
            ann_path = WORKSPACE / split / "_annotations.coco.json"
            data = json.loads(ann_path.read_text(encoding="utf-8"))
            images = {im["id"]: im for im in data["images"]}
            cached_key, cached_image = None, None
            for ann in data["annotations"]:
                stats["annotations_total"] += 1
                label = COCO_TO_CLASS.get(ann.get("category_id"))
                im = images.get(ann.get("image_id"))
                box = ann.get("bbox", [])
                status = "failed"
                crop_name = ""
                crop_rel = ""
                if label is None or im is None:
                    stats["invalid_annotations"] += 1
                elif len(box) != 4:
                    stats["invalid_annotations"] += 1
                else:
                    x, y, w, h = map(float, box)
                    width, height = int(im["width"]), int(im["height"])
                    # Export uses floating-point xywh. Clamp <=1 px rounding at right/bottom only.
                    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width + 1 or y + h > height + 1:
                        stats["invalid_annotations"] += 1
                    else:
                        src = WORKSPACE / split / im["file_name"]
                        try:
                            key_img = (split, im["id"])
                            if key_img != cached_key:
                                if cached_image is not None:
                                    cached_image.close()
                                cached_image = Image.open(src).convert("RGB")
                                cached_key = key_img
                            image = cached_image
                            if image.size != (width, height):
                                raise ValueError(f"dimension mismatch annotation={width}x{height} image={image.size}")
                            x0, y0 = max(0, int(x)), max(0, int(y))
                            x1, y1 = min(width, int(round(x + w))), min(height, int(round(y + h)))
                            if x1 <= x0 or y1 <= y0:
                                raise ValueError("zero-area crop")
                            key = (split, im["file_name"], ann["id"])
                            if key in seen_crop_keys:
                                stats["duplicate_crop_records"] += 1
                                status = "duplicate_skipped"
                            else:
                                seen_crop_keys.add(key)
                                crop = image.crop((x0, y0, x1, y1))
                                crop_name = f"{Path(im['file_name']).stem}_ann{ann['id']}.jpg"
                                destination = out / "processed" / label / crop_name
                                crop.save(destination, "JPEG", quality=90, optimize=False)
                                crop_rel = destination.relative_to(ROOT).as_posix()
                                status = "success"
                                stats["crops_success"] += 1
                                stats[label] += 1
                        except (OSError, ValueError, UnidentifiedImageError, FileNotFoundError) as exc:
                            status = "failed"
                            logging.error("%s image=%s annotation=%s error=%s", split, im.get("file_name"), ann.get("id"), exc)
                if status == "failed":
                    stats["crop_failures"] += 1
                    logging.error("Unprocessed annotation split=%s image=%s annotation=%s", split, im and im.get("file_name"), ann.get("id"))
                file_name = im.get("file_name", "") if im else ""
                writer.writerow({"crop_filename": crop_name, "crop_path": crop_rel,
                    "original_image": f"{split}/{file_name}", "annotation_file": f"{split}/_annotations.coco.json",
                    "parking_space_id": "", "camera_or_lot_id": "not available in export",
                    "recording_date_or_session": file_name[:10] if file_name else "",
                    "original_occupancy_label": {1: "space-empty", 2: "space-occupied"}.get(ann.get("category_id"), "unknown"),
                    "class_label": label or "unknown", "bbox_x": box[0] if len(box) == 4 else "",
                    "bbox_y": box[1] if len(box) == 4 else "", "bbox_width": box[2] if len(box) == 4 else "",
                    "bbox_height": box[3] if len(box) == 4 else "", "extraction_status": status,
                    "source_split": split, "source_image_id": ann.get("image_id", ""), "annotation_id": ann.get("id", "")})
            if cached_image is not None:
                cached_image.close()
    stats["annotation_rows"] = sum(1 for _ in rows_path.open(encoding="utf-8-sig")) - 1
    report = dict(stats)
    report.update({"source_annotation_format": "COCO JSON", "source_images_referenced_in_place": True,
                   "source_dataset": str(WORKSPACE), "class_mapping": {"space-empty": "Free", "space-occupied": "Busy"},
                   "crop_policy": "xywh crop; floor left/top, rounded right/bottom, clamped to image bounds"})
    write_json(ROOT / "outputs" / "extraction_report.json", report)
    # Representative labeled crop montage for visual QA.
    from PIL import ImageDraw
    samples = []
    rng = random.Random(73)
    for label in ("Free", "Busy"):
        paths = list((out / "processed" / label).glob("*.jpg"))
        samples.extend((label, p) for p in rng.sample(paths, min(24, len(paths))))
    tile_w, tile_h = 220, 160
    sheet = Image.new("RGB", (tile_w * 4, tile_h * ((len(samples) + 3) // 4)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, path) in enumerate(samples):
        with Image.open(path) as crop:
            crop.thumbnail((tile_w - 8, tile_h - 26))
            x, y = (i % 4) * tile_w, (i // 4) * tile_h
            sheet.paste(crop, (x + (tile_w - crop.width) // 2, y + 2))
            draw.text((x + 5, y + tile_h - 21), f"{label}: {path.name[:26]}", fill="black")
    (ROOT / "outputs").mkdir(exist_ok=True)
    sheet.save(ROOT / "outputs" / "dataset_contact_sheet.png")
    logging.info("Extraction complete %s", report)
    return report


if __name__ == "__main__":
    print(json.dumps(extract(), indent=2))
