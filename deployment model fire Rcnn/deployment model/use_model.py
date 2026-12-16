"""use_model.py — standalone inference for the Indoor Fire/Smoke/Safe CNN.

Upload this file together with the saved model files to Hugging Face and
anyone can run predictions with only:  pip install tensorflow pillow numpy
(opencv-python recommended for sliding-window mode; everything else works
without it).

Expected files (same folder as this script):
    model_final.keras            full model (preferred)
    conv_block.keras             encoder  (Input -> ... -> Flatten, 9216-d)
    dnn_head.keras               decoder  (9216-d -> Dense -> 3 softmax)
    preprocessing.json           optional  (input size; default 96x96)
    class_indices.json           optional  (class names/order)
    decision_config.json         optional  (temperature + fire threshold)
    window_config.json           optional  (sliding-window params)

If model_final.keras is missing, the script automatically falls back to the
encoder/decoder pair:  features = conv_block(x); probs = dnn_head(features).

Classes: fire / smoke / safe  (softmax probabilities)
Input  : any image -> PIL RGB -> resize BILINEAR to 96x96 -> float32 0-255
         (the 1/255 Rescaling is INSIDE the saved model)
Decision: probs = softmax(log(p)/T); predict 'fire' if p_fire >= t_fire,
          else argmax. Defaults T=1.35, t_fire=0.20 (override via
          decision_config.json).

SLIDING-WINDOW MODE (--windows):
  Multi-scale windows (default 48/64/96 px, stride = size*0.25) are tiled
over the image, edge-density filtered (Canny), each crop is classified,
and windows with p_fire >= t_window are merged into fire boxes via a
heat-map + connected components. Boxes below min_box_conf are dropped.
  Requires opencv-python for the edge filter + box merging; without it the
  script keeps all windows and merges boxes greedily.

Model card (test set, 1,486 images):
    argmax        acc 0.889 | macro-F1 0.886 | fire->safe 4.4%
    +threshold    acc 0.862 | macro-F1 0.858 | fire->safe 2.7%, fire recall 0.908

CLI:
    python use_model.py photo.jpg [more.jpg ...]
    python use_model.py photo.jpg --windows [--out annotated.png]
    python use_model.py photo.jpg --windows --window-sizes "32 48 64" \
        --stride-frac 0.25 --edge-thr 0.005 --t-window 0.8 \
        --min-box-conf 0.97 --batch-size 32

Python API:
    from use_model import FireSmokeSafePredictor
    pred = FireSmokeSafePredictor(".")          # folder with the .keras files
    print(pred.predict("photo.jpg"))
    print(pred.predict_batch(["a.jpg", "b.jpg"]))
    print(pred.predict_windows("photo.jpg"))   # sliding-window detections
"""
import os, json, sys, argparse, time
import numpy as np

# ---------------------------------------------------------------- config
HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_INPUT_SIZE = [96, 96]
DEFAULT_CLASSES = ["fire", "smoke", "safe"]
DEFAULT_TEMPERATURE = 1.35
DEFAULT_FIRE_THRESHOLD = 0.20

# sliding-window defaults (overridden by window_config.json)
WIN_SIZES = [48, 64, 96]
WIN_STRIDE = 8
WIN_STRIDE_FRAC = 0.25
WIN_EDGE_THR = 0.005
WIN_T_WINDOW = 0.80
WIN_MIN_BOX_CONF = 0.97
WIN_BATCH = 32

try:
    import cv2  # optional: edge filter + box merging + annotation
except Exception:
    cv2 = None


def _load_json(name, default):
    p = os.path.join(HERE, name)
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            pass
    return default


def _load_json_in(folder, name):
    p = os.path.join(folder, name)
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            return None
    return None


def load_config(model_dir=None):
    """Read optional sidecar JSONs; JSONs next to the .keras files win,
    then this script's folder, then built-in defaults."""
    d = model_dir or HERE
    pp = _load_json_in(d, "preprocessing.json") or _load_json("preprocessing.json", {})
    ci = _load_json_in(d, "class_indices.json") or _load_json("class_indices.json", {})
    dc = _load_json_in(d, "decision_config.json") or _load_json("decision_config.json", {})

    size = pp.get("input_size", DEFAULT_INPUT_SIZE)
    h, w = int(size[0]), int(size[1])

    idx_to_class = ci.get("idx_to_class", DEFAULT_CLASSES)
    if isinstance(idx_to_class, dict):
        idx_to_class = [idx_to_class[str(i)] for i in range(len(idx_to_class))]
    idx_to_class = list(idx_to_class)

    classes = ci.get("class_to_idx")
    if classes:  # derive order from class_to_idx if idx_to_class missing
        idx_to_class = [c for c, _ in sorted(classes.items(), key=lambda kv: kv[1])]

    fire_i = dc.get("fire_class_index")
    if fire_i is None:
        fire_i = idx_to_class.index("fire") if "fire" in idx_to_class else 0

    return {
        "size": (h, w),
        "classes": idx_to_class,
        "temperature": float(dc.get("temperature", DEFAULT_TEMPERATURE) or 1.0),
        "fire_threshold": dc.get("fire_threshold", DEFAULT_FIRE_THRESHOLD),
        "fire_index": int(fire_i),
        "model_dir": d,
    }


def load_window_config(model_dir=None, overrides=None):
    """window_config.json next to the model/script wins; overrides last."""
    cfg = {"sizes": list(WIN_SIZES), "stride": WIN_STRIDE,
           "stride_frac": WIN_STRIDE_FRAC, "edge_thr": WIN_EDGE_THR,
           "t_window": WIN_T_WINDOW, "min_box_conf": WIN_MIN_BOX_CONF,
           "batch_size": WIN_BATCH}
    for folder in ([model_dir] if model_dir else []) + [HERE]:
        j = _load_json_in(folder, "window_config.json")
        if j:
            for k in cfg:
                if k in j:
                    cfg[k] = j[k]
            break
    if overrides:
        for k, v in overrides.items():
            if k not in cfg:
                continue
            if v is None and k != "stride_frac":
                continue   # explicit None allowed only for stride_frac
            cfg[k] = v
    return cfg


# ------------------------------------------------------- preprocessing
def preprocess_path(path, size):
    """Image file -> float32 (1,H,W,3) raw 0-255. Matches training contract."""
    from PIL import Image
    with Image.open(path) as im:
        if getattr(im, "is_animated", False):
            im.seek(0)
        im = im.convert("RGB")
    h, w = size
    im = im.resize((w, h), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32)
    return arr[None, ...]


def preprocess_pil(pil_image, size):
    from PIL import Image
    im = pil_image.convert("RGB")
    h, w = size
    im = im.resize((w, h), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)[None, ...]


def preprocess_crop(pil_crop, size):
    """PIL crop -> float32 (1,H,W,3) raw 0-255 (same BILINEAR contract)."""
    from PIL import Image
    im = pil_crop.convert("RGB")
    h, w = size
    im = im.resize((w, h), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)[None, ...]


# ------------------------------------------------------------- decision
def _temperature_scale(probs, T):
    p = np.asarray(probs, dtype=np.float64)
    if T and abs(T - 1.0) > 1e-9:
        z = np.log(np.clip(p, 1e-12, 1.0)) / float(T)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(axis=-1, keepdims=True)
    return p


def apply_decision(probs, cfg):
    """probs: (3,) array -> dict with label, confidence, probabilities."""
    probs = _temperature_scale(probs, cfg.get("temperature"))
    idx = int(np.argmax(probs))
    rule = "argmax"
    t = cfg.get("fire_threshold")
    if t is not None and probs[cfg["fire_index"]] >= float(t):
        idx = cfg["fire_index"]
        rule = "fire_threshold"
    classes = cfg["classes"]
    return {
        "predicted_class": classes[idx],
        "confidence": float(probs[idx]),
        "probabilities": {classes[i]: float(probs[i]) for i in range(len(probs))},
        "rule": rule,
    }


# ------------------------------------------------- sliding windows
def generate_windows(W, H, sizes, stride=None, stride_frac=None):
    """All (x, y, w, h) windows. step = max(1, int(s*stride_frac)) when
    stride_frac given, else absolute stride px (default 8)."""
    if stride is None:
        stride = WIN_STRIDE
    wins = []
    for s in sizes:
        s = int(s)
        if s > W or s > H:
            continue
        step = (max(1, int(s * float(stride_frac)))
                if stride_frac is not None else max(1, int(stride)))
        ys = list(range(0, H - s + 1, step)) or [0]
        xs = list(range(0, W - s + 1, step)) or [0]
        if ys[-1] != H - s:
            ys.append(H - s)
        if xs[-1] != W - s:
            xs.append(W - s)
        for y in ys:
            for x in xs:
                wins.append((x, y, s, s))
    return wins


def _edge_densities(rgb, windows):
    """Edge-pixel density per window via Canny + integral image.
    Returns None if cv2 unavailable (caller keeps all windows)."""
    if cv2 is None:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    integ = cv2.integral(edges)
    dens = []
    for (x, y, w, h) in windows:
        ssum = (integ[y + h, x + w] - integ[y, x + w]
                - integ[y + h, x] + integ[y, x])
        dens.append(ssum / float(w * h))
    return np.asarray(dens)


def _merge_boxes_greedy(fire_wins):
    """Fallback box merge without cv2: union of intersecting window rects."""
    boxes = [{"x": x, "y": y, "w": w, "h": h, "confidence": float(pf)}
             for (x, y, w, h), pf in fire_wins]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if not (a["x"] + a["w"] < b["x"] or b["x"] + b["w"] < a["x"]
                        or a["y"] + a["h"] < b["y"] or b["y"] + b["h"] < a["y"]):
                    x0, y0 = min(a["x"], b["x"]), min(a["y"], b["y"])
                    x1 = max(a["x"] + a["w"], b["x"] + b["w"])
                    y1 = max(a["y"] + a["h"], b["y"] + b["h"])
                    a.update({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                              "confidence": max(a["confidence"],
                                                b["confidence"])})
                    boxes.pop(j)
                    merged = True
                    break
            if merged:
                break
    for b in boxes:
        b["cx"] = int(b["x"] + b["w"] / 2)
        b["cy"] = int(b["y"] + b["h"] / 2)
    return boxes


def _merge_boxes_cv(pil_img, fire_wins):
    """Heat-map + connected components merge (same as detect/windows.py)."""
    W, H = pil_img.size
    heat = np.zeros((H, W), dtype=np.float32)
    for (x, y, w, h), pf in fire_wins:
        heat[y:y + h, x:x + w] = np.maximum(heat[y:y + h, x:x + w], pf)
    mask = (heat > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 16:
            continue
        boxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h),
                      "cx": int(x + w / 2), "cy": int(y + h / 2),
                      "confidence": float(heat[labels == i].max())})
    return boxes


def _annotate(pil_img, boxes):
    """Draw 'FIRE <conf>%' boxes; needs cv2. Returns PIL.Image or None."""
    if cv2 is None:
        return None
    rgb = np.array(pil_img.convert("RGB"))
    for b in boxes:
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        cv2.rectangle(rgb, (x, y), (x + w, y + h), (255, 60, 40), 3)
        cv2.putText(rgb, f"FIRE {b['confidence']*100:.0f}%",
                    (x, max(y - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 60, 40), 2, cv2.LINE_AA)
    from PIL import Image
    return Image.fromarray(rgb)


# ------------------------------------------------------------- predictor
class FireSmokeSafePredictor:
    """Loads .keras model(s) and predicts fire/smoke/safe."""

    def __init__(self, model_dir=None):
        import tensorflow as tf
        self._tf = tf
        # search order: explicit dir -> script dir -> script_dir/artifacts
        # (artifacts/ is where this repo keeps the .keras files; on Hugging
        # Face all files sit next to use_model.py so the first hit wins)
        candidates = [model_dir, HERE, os.path.join(HERE, "artifacts")]
        d = None
        for c in candidates:
            if not c:
                continue
            c = os.path.abspath(c)
            if (os.path.exists(os.path.join(c, "model_final.keras")) or
                    (os.path.exists(os.path.join(c, "conv_block.keras")) and
                     os.path.exists(os.path.join(c, "dnn_head.keras")))):
                d = c
                break
        if d is None:
            raise FileNotFoundError(
                "No model found. Need model_final.keras or "
                "conv_block.keras + dnn_head.keras next to use_model.py")
        self.cfg = load_config(d)
        self.win_cfg = load_window_config(d)
        full = os.path.join(d, "model_final.keras")
        enc = os.path.join(d, "conv_block.keras")
        dec = os.path.join(d, "dnn_head.keras")
        if os.path.exists(full):
            self.mode = "full"
            self.model = tf.keras.models.load_model(full)
        elif os.path.exists(enc) and os.path.exists(dec):
            self.mode = "encoder_decoder"
            self.conv_block = tf.keras.models.load_model(enc)
            self.dnn_head = tf.keras.models.load_model(dec)
        else:
            raise FileNotFoundError(
                f"No model found in {d}: need model_final.keras or "
                "conv_block.keras + dnn_head.keras")

    def _batch_probs(self, xs):
        """xs: (N,H,W,3) array -> (N,3) probs (full or encoder/decoder)."""
        if self.mode == "full":
            return self.model.predict(xs, verbose=0)
        feat = self.conv_block.predict(xs, verbose=0)
        return self.dnn_head.predict(feat, verbose=0)

    def _probs(self, x):
        return self._batch_probs(x)[0]

    def predict(self, image):
        """image: file path (str) or PIL.Image -> result dict."""
        if isinstance(image, str):
            x = preprocess_path(image, self.cfg["size"])
        else:
            x = preprocess_pil(image, self.cfg["size"])
        return apply_decision(self._probs(x), self.cfg)

    def predict_batch(self, images):
        """images: list of paths or PIL images -> list of result dicts."""
        xs = [preprocess_path(p, self.cfg["size"]) if isinstance(p, str)
              else preprocess_pil(p, self.cfg["size"]) for p in images]
        x = np.concatenate(xs, axis=0)
        return [apply_decision(p, self.cfg)
                for p in self._batch_probs(x)]

    # ------------------------------------------------ sliding windows
    def predict_windows(self, image, overrides=None, save_annotated=None):
        """Sliding-window fire localization.

        image: path or PIL.Image. overrides: dict of window params.
        Returns {ok, detections, stats, annotated?(PIL.Image)}.
        """
        from PIL import Image
        cfg = load_window_config(self.cfg["model_dir"], overrides)
        if isinstance(image, str):
            with Image.open(image) as im:
                if getattr(im, "is_animated", False):
                    im.seek(0)
                pil = im.convert("RGB")
        else:
            pil = image.convert("RGB")
        W, H = pil.size
        t0 = time.time()

        windows = generate_windows(W, H, cfg["sizes"], cfg["stride"],
                                   cfg["stride_frac"])
        if not windows:
            return {"ok": False, "reason": "image smaller than all window sizes",
                    "detections": [], "stats": {"total_windows": 0}}

        rgb = np.asarray(pil)
        dens = _edge_densities(rgb, windows)
        if dens is not None and cfg["edge_thr"] > 0:
            kept = [w for w, d in zip(windows, dens) if d >= cfg["edge_thr"]]
        else:
            kept = list(windows)
        stats = {"total_windows": len(windows), "kept_windows": len(kept),
                 "edge_thr": cfg["edge_thr"], "sizes": cfg["sizes"],
                 "stride_frac": cfg["stride_frac"], "t_window": cfg["t_window"],
                 "min_box_conf": cfg["min_box_conf"]}
        if not kept:
            stats["time_s"] = round(time.time() - t0, 3)
            return {"ok": True, "reason": "no windows passed edge filter",
                    "detections": [], "stats": stats}

        # batched inference over window crops
        bs = int(cfg["batch_size"])
        probs_all = []
        for i in range(0, len(kept), bs):
            chunk = kept[i:i + bs]
            xs = np.concatenate(
                [preprocess_crop(pil.crop((x, y, x + w, y + h)),
                                 self.cfg["size"]) for (x, y, w, h) in chunk],
                axis=0)
            probs_all.append(self._batch_probs(xs))
        probs = _temperature_scale(np.concatenate(probs_all, axis=0),
                                   self.cfg.get("temperature"))
        p_fire = probs[:, self.cfg["fire_index"]]
        fire_wins = [((x, y, w, h), float(pf))
                     for (x, y, w, h), pf in zip(kept, p_fire)
                     if pf >= cfg["t_window"]]

        if cv2 is not None:
            boxes = _merge_boxes_cv(pil, fire_wins)
        else:
            boxes = _merge_boxes_greedy(fire_wins)
        boxes = [b for b in boxes if b["confidence"] >= cfg["min_box_conf"]]
        boxes.sort(key=lambda b: -b["confidence"])

        stats["time_s"] = round(time.time() - t0, 3)
        stats["n_fire_windows"] = len(fire_wins)
        stats["p_fire_max"] = float(p_fire.max()) if len(p_fire) else 0.0
        out = {"ok": True, "detections": boxes, "stats": stats}
        ann = _annotate(pil, boxes) if boxes else None
        if ann is not None:
            out["annotated"] = ann
            if save_annotated:
                ann.save(save_annotated)
        return out


# ------------------------------------------------------------------ CLI
def _parse_args(argv):
    p = argparse.ArgumentParser(description="fire/smoke/safe predictor")
    p.add_argument("images", nargs="+")
    p.add_argument("--windows", action="store_true",
                   help="enable sliding-window fire localization")
    p.add_argument("--window-sizes", default=None,
                   help='e.g. "48 64 96"')
    p.add_argument("--stride", type=int, default=None,
                   help="absolute stride px (disables stride_frac)")
    p.add_argument("--stride-frac", type=float, default=None,
                   help="proportional stride = window_size * frac")
    p.add_argument("--edge-thr", type=float, default=None)
    p.add_argument("--t-window", type=float, default=None)
    p.add_argument("--min-box-conf", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--out", default=None, help="save annotated image here")
    return p.parse_args(argv)


def _window_overrides(args):
    ov = {}
    if args.window_sizes:
        ov["sizes"] = [int(s) for s in args.window_sizes.split()]
    for k in ("edge_thr", "t_window", "min_box_conf", "batch_size"):
        v = getattr(args, k)
        if v is not None:
            ov[k] = v
    if args.stride_frac is not None:
        ov["stride_frac"] = args.stride_frac
    if args.stride is not None:
        ov["stride"] = args.stride
        if args.stride_frac is None:
            ov["stride_frac"] = None   # absolute mode
    return ov or None


def main():
    args = _parse_args(sys.argv[1:])
    pred = FireSmokeSafePredictor(HERE)
    ov = _window_overrides(args) if args.windows else None
    for path in args.images:
        try:
            r = pred.predict(path)
        except Exception as e:
            print(f"{path}: ERROR {e}")
            continue
        probs = "  ".join(f"{c}={p*100:.1f}%"
                          for c, p in sorted(r["probabilities"].items(),
                                             key=lambda kv: -kv[1]))
        print(f"{os.path.basename(path)} -> {r['predicted_class'].upper()} "
              f"({r['confidence']*100:.1f}%) [{r['rule']}]  {probs}")
        if args.windows:
            try:
                out_png = args.out or (
                    os.path.splitext(path)[0] + "_windows.png")
                res = pred.predict_windows(path, overrides=ov,
                                           save_annotated=out_png)
                st = res.get("stats", {})
                print(f"   [windows] total={st.get('total_windows')} "
                      f"kept={st.get('kept_windows')} "
                      f"time={st.get('time_s')}s")
                if not res.get("ok"):
                    print(f"   [windows] {res.get('reason')}")
                else:
                    dets = res["detections"]
                    print(f"   [windows] fire windows={st.get('n_fire_windows')} "
                          f"boxes={len(dets)}")
                    for b in dets:
                        print(f"      box x={b['x']} y={b['y']} w={b['w']} "
                              f"h={b['h']} center=({b['cx']},{b['cy']}) "
                              f"conf={b['confidence']*100:.0f}%")
                    if "annotated" in res:
                        print(f"   [windows] annotated -> {out_png}")
            except Exception as e:
                print(f"   [windows] ERROR {e}")


if __name__ == "__main__":
    main()
