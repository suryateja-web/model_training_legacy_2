#!/usr/bin/env python3
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import yaml
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def load_yaml(path: Path):
    return yaml.safe_load(path.read_text())


def parse_label_file(path: Path):
    bboxes = []
    if not path.exists():
        return bboxes, [f"missing:{path}"]
    errors = []
    for i, line in enumerate(path.read_text().splitlines()):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            errors.append(f"{path}:{i+1}: bad format")
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:5])
            bboxes.append((cls, x, y, w, h))
        except Exception:
            errors.append(f"{path}:{i+1}: parse error")
    return bboxes, errors


def validate_bbox(cls, x, y, w, h, num_classes):
    errs = []
    if cls < 0 or cls >= num_classes:
        errs.append("class_out_of_range")
    for v in (x, y, w, h):
        if math.isnan(v) or math.isinf(v):
            errs.append("nan_or_inf")
            break
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
        errs.append("bbox_out_of_bounds")
    return errs


def main():
    ap = argparse.ArgumentParser(description="Verify YOLO dataset and produce summary")
    ap.add_argument("--data", required=True, help="Ultralytics dataset yaml")
    ap.add_argument("--out-dir", default="reports", help="Output directory for reports")
    args = ap.parse_args()

    data_path = Path(args.data)
    cfg = load_yaml(data_path)
    root = Path(cfg["path"]).resolve()
    names = cfg.get("names", {})
    num_classes = len(names)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "dataset": str(root),
        "num_classes": num_classes,
        "splits": {},
        "errors": [],
    }

    class_counts = Counter()
    error_counts = Counter()

    for split in ("train", "val"):
        split_rel = cfg.get(split)
        if not split_rel:
            continue
        img_dir = root / split_rel
        label_dir = root / "labels" / split
        images = [p for p in img_dir.rglob('*') if p.suffix.lower() in IMG_EXTS]
        missing_labels = 0
        bbox_count = 0
        split_errors = []

        for img in images:
            label = label_dir / (img.stem + ".txt")
            bboxes, errs = parse_label_file(label)
            if not label.exists():
                missing_labels += 1
                continue
            for e in errs:
                split_errors.append(e)
            for (cls, x, y, w, h) in bboxes:
                bbox_count += 1
                class_counts[cls] += 1
                for e in validate_bbox(cls, x, y, w, h, num_classes):
                    error_counts[e] += 1
                    split_errors.append(f"{label}: {e}")

        summary["splits"][split] = {
            "images": len(images),
            "missing_labels": missing_labels,
            "bboxes": bbox_count,
            "label_dir": str(label_dir),
            "image_dir": str(img_dir),
        }
        summary["errors"].extend(split_errors[:50])  # cap

    # save summary json
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))

    # class distribution plot
    if num_classes > 0 and class_counts:
        classes = list(range(num_classes))
        counts = [class_counts.get(i, 0) for i in classes]
        plt.figure(figsize=(12, 4))
        plt.bar(classes, counts)
        plt.title("Class distribution (train+val)")
        plt.xlabel("Class ID")
        plt.ylabel("Instances")
        plt.tight_layout()
        plt.savefig(out_dir / "class_distribution.png", dpi=200)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
