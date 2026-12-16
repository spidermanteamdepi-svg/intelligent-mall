"""Evaluate the one-class waste detector on a class-agnostic held-out test set."""
import json
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEIGHTS = ROOT / 'Waste_Detection' / 'Waste_Detection' / 'models' / 'best.pt'
DATASET = ROOT / 'Waste_Detection' / 'Waste_Detection' / 'dataset'
OUT = HERE / 'waste_evaluation.json'


def main():
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f'Model weights not found: {WEIGHTS}')
    image_dir = DATASET / 'images' / 'test'
    label_dir = DATASET / 'labels' / 'test'
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f'Expected labeled test split under {DATASET}')

    model = YOLO(str(WEIGHTS))
    if len(model.names) != 1:
        raise ValueError(f"Expected one-class waste weights, found classes: {model.names}")

    # Dataset labels distinguish biodegradable, non-biodegradable and e-waste,
    # while these weights can only predict the generic `waste` class. Remap all
    # labeled waste instances to class 0 to get a fair class-agnostic detection eval.
    counts = Counter()
    with tempfile.TemporaryDirectory(prefix='mall_waste_eval_') as temp:
        temp_root = Path(temp)
        test_images = temp_root / 'images' / 'test'
        test_labels = temp_root / 'labels' / 'test'
        test_images.mkdir(parents=True)
        test_labels.mkdir(parents=True)
        image_files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
        if not image_files:
            raise ValueError(f'No test images found in {image_dir}')
        for image in image_files:
            shutil.copy2(image, test_images / image.name)
            original = label_dir / f'{image.stem}.txt'
            mapped_lines = []
            if original.exists():
                for line in original.read_text(encoding='utf-8').splitlines():
                    if not line.strip():
                        continue
                    values = line.split()
                    class_id = int(values[0])
                    counts[class_id] += 1
                    mapped_lines.append('0 ' + ' '.join(values[1:]))
            (test_labels / f'{image.stem}.txt').write_text('\n'.join(mapped_lines), encoding='utf-8')

        data_yaml = temp_root / 'data.yaml'
        data_yaml.write_text(
            f"path: {json.dumps(str(temp_root))}\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n  0: waste\n",
            encoding='utf-8',
        )
        metrics = model.val(
            data=str(data_yaml), split='test', verbose=False, plots=True,
            project=str(HERE / 'waste_eval_runs'), name='heldout_test', exist_ok=True,
        )

    box = metrics.box
    report = {
        'model': 'waste_detection',
        'dataset_split': 'held-out test; class-agnostic remap',
        'evaluated_at': datetime.now(timezone.utc).isoformat(),
        'weights': str(WEIGHTS.relative_to(ROOT)),
        'model_classes': model.names,
        'original_test_class_instances': dict(sorted(counts.items())),
        'images': len(image_files),
        'instances': sum(counts.values()),
        'metrics': {
            'precision': float(box.mp),
            'recall': float(box.mr),
            'map50': float(box.map50),
            'map50_95': float(box.map),
            'per_class_map50_95': [float(x) for x in box.maps],
        },
        'note': 'All three waste taxonomy labels were mapped to generic waste because the supplied weights predict one class only. Metrics measure object detection, not bin fill percentage or pickup need.',
    }
    OUT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
