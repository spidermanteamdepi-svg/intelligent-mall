"""Fresh-process smoke check for saved-model inference."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from .common import ROOT
from .predict import predict_parking


def main() -> None:
    pack = np.load(ROOT / "outputs" / "test_predictions.npz")
    indices = np.linspace(0, len(pack["y"]) - 1, 5, dtype=int)
    results = []
    for index in indices:
        image_path = ROOT / str(pack["paths"][index])
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        actual = "Busy" if int(pack["y"][index]) else "Free"
        prediction = predict_parking(image_path, parking_space_id=f"VERIFY-{int(index)}")
        if prediction["status"] not in ("Free", "Busy") or prediction["available"] is not (prediction["status"] == "Free"):
            raise AssertionError(f"Invalid inference schema: {prediction}")
        results.append({"actual": actual, "prediction": prediction, "correct": actual == prediction["status"],
                        "image_path": str(image_path)})
    encoded = json.dumps(results)
    json.loads(encoded)
    try:
        predict_parking(ROOT / "outputs" / "missing_verification_image.jpg")
        raise AssertionError("Missing image did not raise FileNotFoundError")
    except FileNotFoundError:
        pass
    with tempfile.NamedTemporaryFile(dir=ROOT / "outputs", suffix=".bin", delete=False) as bad_file:
        bad_file.write(b"not a readable image")
        bad_path = Path(bad_file.name)
    try:
        predict_parking(bad_path)
        raise AssertionError("Unreadable image did not raise ValueError")
    except ValueError:
        pass
    finally:
        bad_path.unlink(missing_ok=True)
    report = {"fresh_process": True, "samples": len(results), "correct": sum(r["correct"] for r in results),
              "json_serialization": "passed", "error_handling": "missing and unreadable image checks passed",
              "results": results}
    (ROOT / "outputs" / "inference_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
