"""Flask demo app for the Indoor Fire/Smoke/Safe CNN — self-contained.

Run from this folder:
    pip install -r requirements.txt
    python app.py            # -> http://127.0.0.1:5000

Loads model_final.keras (or conv_block+dnn_head) + the JSON configs that
sit next to this file, via use_model.py — the same code HF users get.
"""
import os, sys, io, json, time, base64, threading, ipaddress, socket
import urllib.parse

import requests
from flask import Flask, request, jsonify, render_template
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from use_model import FireSmokeSafePredictor  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB uploads

PRED = None
LOCK = threading.Lock()
LOW_CONF = 0.60

BLOCKED_NETWORKS = [
    ipaddress.ip_network("127.0.0.0/8"), ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"), ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"), ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("0.0.0.0/8"), ipaddress.ip_network("100.64.0.0/10"),
]


def load_model():
    global PRED
    PRED = FireSmokeSafePredictor(HERE)
    print(f"[app] model loaded mode={PRED.mode} "
          f"classes={PRED.cfg['classes']} input={PRED.cfg['size']}")


def is_blocked_host(hostname):
    try:
        for info in socket.getaddrinfo(hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if any(ip in net for net in BLOCKED_NETWORKS):
                return True
    except Exception:
        return True
    return False


def fetch_image_from_url(url, max_bytes=10 * 1024 * 1024):
    """SSRF-safe image fetch. Returns PIL.Image or raises ValueError."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("only http/https URLs are allowed")
    host = parsed.hostname
    if not host:
        raise ValueError("invalid URL")
    if is_blocked_host(host):
        raise ValueError("blocked address (private/internal network)")
    headers = {"User-Agent": "FireSmokeClassifier/1.0"}
    r = requests.get(url, headers=headers, timeout=10, stream=True,
                     allow_redirects=False)
    hops = 0
    while r.is_redirect and hops < 5:
        r.close()
        nxt = urllib.parse.urljoin(url, r.headers.get("Location", ""))
        p2 = urllib.parse.urlparse(nxt)
        if p2.scheme not in ("http", "https") or not p2.hostname:
            raise ValueError("bad redirect")
        if is_blocked_host(p2.hostname):
            raise ValueError("redirect to blocked address")
        url = nxt
        r = requests.get(url, headers=headers, timeout=10, stream=True,
                         allow_redirects=False)
        hops += 1
    if r.status_code != 200:
        raise ValueError(f"could not fetch URL (HTTP {r.status_code})")
    ct = r.headers.get("Content-Type", "")
    if ct and not ct.startswith("image/"):
        raise ValueError(f"URL did not return an image (content-type: {ct})")
    buf = io.BytesIO()
    total = 0
    for chunk in r.iter_content(65536):
        total += len(chunk)
        if total > max_bytes:
            r.close()
            raise ValueError("image too large (>10MB)")
        buf.write(chunk)
    buf.seek(0)
    try:
        im = Image.open(buf)
        im.load()
        return im
    except Exception:
        raise ValueError("downloaded content is not a valid image")


def _wants_windows(req):
    if req.is_json:
        v = (req.get_json(silent=True) or {}).get("windows")
        if v is not None:
            return str(v).lower() in ("1", "true", "yes", "on")
    v = req.form.get("windows")
    return v is not None and str(v).lower() in ("1", "true", "yes", "on")


def run_prediction(pil_image, source_desc):
    with LOCK:
        r = PRED.predict(pil_image)
    conf = r["confidence"]
    print(f"[predict] {time.strftime('%H:%M:%S')} src={source_desc} "
          f"-> {r['predicted_class']} ({conf*100:.1f}%)")
    return {
        "predicted_class": r["predicted_class"],
        "confidence": conf,
        "probabilities": r["probabilities"],
        "low_confidence": bool(conf < LOW_CONF),
    }


def run_window_detection(pil_image):
    with LOCK:
        res = PRED.predict_windows(pil_image.convert("RGB"))
    out = {"stats": res.get("stats", {}),
           "detections": res.get("detections", []),
           "ok": res.get("ok", False), "reason": res.get("reason")}
    ann = res.get("annotated")
    if ann is not None:
        buf = io.BytesIO()
        ann.save(buf, format="PNG")
        out["annotated_image"] = "data:image/png;base64," + \
            base64.b64encode(buf.getvalue()).decode()
    return out


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "model_loaded": PRED is not None,
        "classes": PRED.cfg["classes"] if PRED else None,
        "input_size": list(PRED.cfg["size"]) if PRED else None,
        "mode": getattr(PRED, "mode", None),
    })


@app.route("/predict", methods=["POST"])
def predict():
    if PRED is None:
        return jsonify({"error": "model not loaded"}), 500

    pil_image = None
    source_desc = "unknown"

    if "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        try:
            im = Image.open(f.stream)
            im.load()
            pil_image = im
            source_desc = f"upload:{f.filename}"
        except Exception:
            return jsonify({"error": "uploaded file is not a valid image"}), 415
    else:
        url = None
        if request.is_json:
            url = (request.get_json(silent=True) or {}).get("url")
        if not url:
            url = request.form.get("url")
        if url:
            try:
                pil_image = fetch_image_from_url(url.strip())
                source_desc = f"url:{url[:80]}"
            except ValueError as e:
                return jsonify({"error": str(e)}), 422
            except requests.RequestException:
                return jsonify({"error": "could not reach the URL"}), 422
        else:
            return jsonify({"error": "no image provided (file or url)"}), 400

    try:
        result = run_prediction(pil_image, source_desc)
    except Exception as e:
        return jsonify({"error": f"prediction failed: {e}"}), 500

    if _wants_windows(request):
        try:
            result["windows"] = run_window_detection(pil_image)
        except Exception as e:
            result["windows"] = {"error": str(e)}
    return jsonify(result)


if __name__ == "__main__":
    load_model()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=False, threaded=True)
