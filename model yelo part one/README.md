# yelo — YOLO fire detector

Fire-only object detection trained on the project's `dataset_built/` images.

`dataset_built/` is classification-only (no boxes), so
`build_yolo_dataset.py` recovers the **real** bounding boxes by pHash-matching
every image against the original labeled datasets in `raw/extracted/`
(ISFire-4, KienIndoor — see `raw_phash_index.csv`). Images with no recoverable
fire box become background (safe/smoke = negatives); fire-class images that
can't be matched are excluded so the model never learns "fire -> no box".
Fire-boxed images are oversampled in train to fix the class imbalance.

## Layout

```
yelo/
  build_yelo_dataset.py   # dataset_built -> YOLO detection dataset
  train.py                # training entrypoint
  app.py                  # live webcam / video / image inference
  data.yaml               # generated
  dataset/{images,labels}/{train,val,test}/
  runs/fire_det/          # Ultralytics outputs (results.csv, curves, weights)
  weights/best.pt         # copy of best checkpoint for app.py
  build_report.txt        # match/split/balance stats
```

## Rebuild the dataset

```bash
python yelo/build_yelo_dataset.py            # uses cached raw_phash_index.csv
python yelo/build_yelo_dataset.py --force-index   # recompute raw hashes
```

## Train

```bash
pip install ultralytics
python yelo/train.py                     # yolo11n, 50 epochs, batch 8
python yelo/train.py --epochs 100 --weights yolo11s.pt --batch 16
```

Best weights land in `yelo/weights/best.pt`; full logs/curves in
`yelo/runs/fire_det/`.

## Run live

```bash
python yelo/app.py                  # webcam
python yelo/app.py --source video.mp4
python yelo/app.py --source fire.jpg
python yelo/app.py --conf 0.3
```

`q`/`ESC` quits, `SPACE` pauses.
