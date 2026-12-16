"""app.py — live fire detection with the trained YOLO model.

Usage:
    python yelo/app.py                          # webcam (device 0)
    python yelo/app.py --source 1                # second camera
    python yelo/app.py --source video.mp4        # video file
    python yelo/app.py --source photo.jpg        # single image
    python yelo/app.py --conf 0.3 --imgsz 640

Controls:  q / ESC = quit,  SPACE = pause
"""
import os
import sys
import time
import argparse

import cv2

YELO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(YELO_DIR, "weights", "best.pt")


def find_model(path):
    if os.path.exists(path):
        return path
    # fall back to the latest training run
    runs = os.path.join(YELO_DIR, "runs")
    if os.path.isdir(runs):
        cands = []
        for dp, _, fns in os.walk(runs):
            for fn in fns:
                if fn == "best.pt":
                    cands.append(os.path.join(dp, fn))
        if cands:
            return max(cands, key=os.path.getmtime)
    return path


def draw_detections(frame, results, conf, track_counts=None,
                    min_track_frames=1):
    for r in results:
        names = r.names or {0: "fire"}
        ids = getattr(r.boxes, "id", None)
        for i, box in enumerate(r.boxes):
            c = float(box.conf[0])
            if c < conf:
                continue
            tid = int(ids[i]) if ids is not None else None
            if track_counts is not None:
                if tid is None:
                    continue
                track_counts[tid] = track_counts.get(tid, 0) + 1
                if track_counts[tid] < min_track_frames:
                    continue
            cls = int(box.cls[0])
            label = names.get(cls, str(cls))
            if tid is not None:
                label = f"{label}#{tid}"
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"{label} {c:.2f}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--source", default="0",
                    help="webcam index, video file, or image file")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--track", action="store_true",
                    help="enable ByteTrack multi-object tracking")
    ap.add_argument("--track-frames", type=int, default=2,
                    help="frames a track must persist before it is drawn")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    model_path = find_model(args.model)
    if not os.path.exists(model_path):
        sys.exit(f"model not found: {model_path}\n"
                 "train first: python yelo/train.py")

    from ultralytics import YOLO
    model = YOLO(model_path)
    print(f"[model] {model_path}")

    src = args.source
    is_image = os.path.isfile(src) and src.lower().endswith(
        (".jpg", ".jpeg", ".png", ".bmp", ".webp"))

    if is_image:
        img = cv2.imread(src)
        if img is None:
            sys.exit(f"cannot read image: {src}")
        if args.track:
            res = model.track(img, imgsz=args.imgsz, conf=args.conf,
                              device=args.device, persist=True,
                              tracker="bytetrack.yaml", verbose=False)
            out = draw_detections(img.copy(), res, args.conf,
                                  track_counts={}, min_track_frames=1)
        else:
            res = model.predict(img, imgsz=args.imgsz, conf=args.conf,
                                device=args.device, verbose=False)
            out = draw_detections(img.copy(), res, args.conf)
        n = sum(len(r.boxes) for r in res)
        cv2.putText(out, f"detections: {n}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("yelo fire detector", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    try:
        cap_idx = int(src)
        cap = cv2.VideoCapture(cap_idx)
    except ValueError:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"cannot open source: {src}")

    paused = False
    fps_ema = 0.0
    track_counts = {}
    print("running — q/Esc quit, SPACE pause")
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.time()
            if args.track:
                res = model.track(frame, imgsz=args.imgsz, conf=args.conf,
                                  device=args.device, persist=True,
                                  tracker="bytetrack.yaml", verbose=False)
                frame = draw_detections(frame, res, args.conf,
                                        track_counts=track_counts,
                                        min_track_frames=args.track_frames)
            else:
                res = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                                    device=args.device, verbose=False)
                frame = draw_detections(frame, res, args.conf)
            dt = time.time() - t0
            fps = 1.0 / fps_ema if fps_ema else 0
            cv2.putText(frame, f"FPS {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("yelo fire detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
