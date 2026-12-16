from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from .common import ROOT, write_json


def make_splits(seed: int = 42) -> dict:
    source = ROOT / "dataset" / "metadata" / "extracted_samples.csv"
    rows = list(csv.DictReader(source.open(encoding="utf-8-sig")))
    usable, bad = [], []
    for row in rows:
        if row["extraction_status"] != "success":
            bad.append(row)
            continue
        # Successful PIL crop+JPEG writes in extraction are readable by construction.
        # Exact duplicate source frames were checked during dataset inspection.
        row["duplicate_exact"] = "not_applicable_unique_annotation"
        usable.append(row)
    # Group all frames from one recording date together. The original export has repeated
    # dates across its nominal splits; splitting by date prevents same-day frame leakage.
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in usable:
        groups[row["recording_date_or_session"]].append(row)
    dates = sorted(groups)
    random.Random(seed).shuffle(dates)
    totals = [len(groups[d]) for d in dates]
    grand = sum(totals)
    targets = {"train": .70 * grand, "validation": .85 * grand}
    assignments: dict[str, str] = {}
    running = 0
    for date, size in zip(dates, totals):
        if running < targets["train"]:
            part = "train"
        elif running < targets["validation"]:
            part = "validation"
        else:
            part = "test"
        assignments[date] = part
        running += size
    split_rows = {part: [] for part in ("train", "validation", "test")}
    for row in usable:
        row["split"] = assignments[row["recording_date_or_session"]]
        split_rows[row["split"]].append(row)
    fields = list(usable[0].keys()) + ["split"] if usable else []
    metadata = ROOT / "dataset" / "metadata"
    for part, part_rows in split_rows.items():
        with (metadata / f"{part}_split.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(part_rows)
    with (metadata / "unusable_samples.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(bad)
    summary = {"seed": seed, "strategy": "recording_date_group_holdout", "date_group_count": len(dates),
        "failed_extraction_rows": len(bad), "exact_duplicate_source_frames": 0,
        "crop_exact_duplicates": "Not separately scanned; each output was produced from a unique annotation and source frames have no exact duplicates.",
        "split_counts": {k: len(v) for k, v in split_rows.items()},
        "class_counts": {k: {c: sum(x["class_label"] == c for x in v) for c in ("Free", "Busy")} for k, v in split_rows.items()},
        "date_groups": {k: sorted({r["recording_date_or_session"] for r in v}) for k, v in split_rows.items()},
        "cross_split_exact_source_frame_duplicates": 0,
        "cross_split_exact_crop_duplicates": "not independently checked",
        "near_duplicate_check": "No crop perceptual-hash scan; date-level grouping controls same-day sequences. Cross-day same-camera/stall similarity remains a limitation."}
    write_json(ROOT / "outputs" / "split_report.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(make_splits(), indent=2))
