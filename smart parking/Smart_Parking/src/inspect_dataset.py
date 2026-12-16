from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .common import ROOT, WORKSPACE, write_json

SPLITS = ("train", "valid", "test")


def main() -> None:
    report = {"format": "COCO", "dataset_root": str(WORKSPACE), "splits": {},
              "images": 0, "annotations": 0, "missing_images": [], "corrupt_images": [],
              "invalid_boxes": 0, "duplicate_file_hashes": 0, "cross_split_duplicate_filenames": 0}
    seen_hashes: dict[str, str] = {}
    filenames: dict[str, set[str]] = collections.defaultdict(set)
    for split in SPLITS:
        ann_path = WORKSPACE / split / "_annotations.coco.json"
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        imgs = {im["id"]: im for im in data["images"]}
        cats = {c["id"]: c["name"] for c in data["categories"]}
        labels = collections.Counter(cats.get(a["category_id"], "UNKNOWN") for a in data["annotations"])
        invalid = 0
        for a in data["annotations"]:
            box = a.get("bbox", [])
            im = imgs.get(a.get("image_id"), {})
            if len(box) != 4 or box[2] <= 0 or box[3] <= 0 or box[0] < 0 or box[1] < 0 or box[0] + box[2] > im.get("width", 0) + 1 or box[1] + box[3] > im.get("height", 0) + 1:
                invalid += 1
        date_counts = collections.Counter()
        missing = []
        corrupt = []
        dims = collections.Counter()
        for im in data["images"]:
            fn = im["file_name"]
            filenames[fn].add(split)
            date_counts[fn[:10]] += 1
            path = WORKSPACE / split / fn
            if not path.exists():
                missing.append(fn)
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    dims[str(image.size)] += 1
            except (OSError, UnidentifiedImageError):
                corrupt.append(fn)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                report["duplicate_file_hashes"] += 1
            else:
                seen_hashes[digest] = fn
        report["splits"][split] = {"images": len(imgs), "annotations": len(data["annotations"]),
            "categories": cats, "label_counts": dict(labels), "invalid_boxes": invalid,
            "missing_images": len(missing), "corrupt_images": len(corrupt), "dimensions": dict(dims),
            "date_groups": len(date_counts), "image_dates": dict(date_counts),
            "annotation_file": str(ann_path)}
        report["missing_images"].extend(f"{split}/{x}" for x in missing)
        report["corrupt_images"].extend(f"{split}/{x}" for x in corrupt)
        report["images"] += len(imgs)
        report["annotations"] += len(data["annotations"])
        report["invalid_boxes"] += invalid
    report["cross_split_duplicate_filenames"] = sum(len(v) > 1 for v in filenames.values())
    report["label_mapping"] = {"space-empty": "Free", "space-occupied": "Busy"}
    report["source_note"] = "COCO export; original XML files are not present."
    write_json(ROOT / "outputs" / "dataset_inspection.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "splits"}, indent=2))
    for split, details in report["splits"].items():
        print(split, {k: details[k] for k in ("images", "annotations", "label_counts", "invalid_boxes", "missing_images", "corrupt_images", "date_groups", "dimensions")})


if __name__ == "__main__":
    main()
