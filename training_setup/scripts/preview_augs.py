#!/usr/bin/env python3
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics.utils.instance import Instances

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def load_yaml(path: Path):
    return yaml.safe_load(path.read_text())


def normalize_names(names):
    if isinstance(names, dict):
        return {int(k): v for k, v in names.items()}
    return {i: v for i, v in enumerate(names)}


def resolve_group_ids(data_yaml: Path, groups_yaml: Path):
    data = load_yaml(data_yaml)
    names = normalize_names(data.get("names", {}))
    name_to_id = {v: k for k, v in names.items()}

    groups = load_yaml(groups_yaml)
    hud_names = set(groups.get("hud_transparent", []))
    ui_names = set(groups.get("ui_opaque", []))
    hud_ids = {name_to_id[n] for n in hud_names if n in name_to_id}
    ui_ids = {name_to_id[n] for n in ui_names if n in name_to_id}
    all_ids = set(names.keys())
    return names, hud_ids, ui_ids, all_ids


def load_labels(label_path):
    boxes = []
    if not label_path.exists():
        return boxes
    def clamp01(v):
        return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:5])
        # Clamp to avoid tiny numerical issues that can break albumentations checks
        x, y, w, h = clamp01(x), clamp01(y), clamp01(w), clamp01(h)
        if w <= 0.0 or h <= 0.0:
            continue
        boxes.append((x, y, w, h, cls))
    return boxes


def draw_boxes(img, boxes, names, line_width=2, hide_labels=False):
    h, w = img.shape[:2]
    for x, y, bw, bh, cls in boxes:
        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), line_width)
        if not hide_labels:
            label = names.get(cls, str(cls))
            cv2.putText(
                img,
                label,
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                max(1, line_width // 2),
            )
    return img


def make_grid(images, cols=2):
    if not images:
        return None
    rows = (len(images) + cols - 1) // cols
    h, w = images[0].shape[:2]
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        grid[r*h:(r+1)*h, c*w:(c+1)*w] = img
    return grid


def main():
    ap = argparse.ArgumentParser(description="Preview augmentations on YOLO dataset")
    ap.add_argument("--data", required=True, help="Dataset yaml")
    ap.add_argument("--split", default="train", choices=["train","val"])
    ap.add_argument("--count", type=int, default=4, help="Number of augmented samples")
    ap.add_argument("--out", default="reports/augs_preview.jpg")
    ap.add_argument("--class-groups", default="configs/class_groups.yaml", help="Class groups YAML")
    ap.add_argument("--class-group", default="all", choices=["all", "hud", "ui", "other"], help="Filter boxes")
    ap.add_argument("--line-width", type=int, default=2, help="Bounding box line width")
    ap.add_argument("--hide-labels", action="store_true", help="Hide class labels")
    args = ap.parse_args()

    cfg = load_yaml(Path(args.data))
    root = Path(cfg["path"]).resolve()
    groups_path = Path(args.class_groups)
    if not groups_path.is_absolute():
        groups_path = Path(__file__).resolve().parents[1] / groups_path
    names, hud_ids, ui_ids, all_ids = resolve_group_ids(Path(args.data), groups_path)

    allowed_ids = None
    if args.class_group == "hud":
        allowed_ids = hud_ids
    elif args.class_group == "ui":
        allowed_ids = ui_ids
    elif args.class_group == "other":
        allowed_ids = all_ids - hud_ids - ui_ids

    img_dir = root / cfg[args.split]
    label_dir = root / "labels" / args.split
    images = [p for p in img_dir.rglob('*') if p.suffix.lower() in IMG_EXTS]
    if not images:
        raise SystemExit("No images found")

    img_path = random.choice(images)
    img = cv2.imread(str(img_path))
    label_path = label_dir / f"{img_path.stem}.txt"
    boxes = load_labels(label_path)

    # Use the same custom pipeline as training
    root_dir = Path(__file__).resolve().parents[1]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    from custom_albumentations import OverlayAwareAlbumentations
    groups_path = Path(args.class_groups)
    if not groups_path.is_absolute():
        groups_path = root_dir / groups_path
    transform = OverlayAwareAlbumentations(
        p=1.0,
        data_yaml=args.data,
        groups_yaml=groups_path,
    )

    renders = []
    for _ in range(args.count):
        if boxes:
            b = [(x, y, w, h) for x, y, w, h, cls in boxes]
            cls_labels = [cls for x, y, w, h, cls in boxes]
        else:
            b, cls_labels = [], []

        instances = Instances(
            bboxes=np.array(b, dtype=np.float32) if b else np.zeros((0, 4), dtype=np.float32),
            bbox_format="xywh",
            normalized=True,
        )
        labels = {
            "img": img.copy(),
            "cls": np.array(cls_labels, dtype=np.int64),
            "instances": instances,
        }
        aug_labels = transform(labels)
        aug_img = aug_labels["img"].copy()
        aug_boxes = [
            (x, y, w, h, cls)
            for (x, y, w, h), cls in zip(aug_labels["instances"].bboxes, aug_labels["cls"])
        ]
        if allowed_ids is not None:
            aug_boxes = [b for b in aug_boxes if b[4] in allowed_ids]
        aug_img = draw_boxes(
            aug_img,
            aug_boxes,
            names,
            line_width=args.line_width,
            hide_labels=args.hide_labels,
        )
        renders.append(aug_img)

    grid = make_grid(renders, cols=2)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if grid is not None:
        cv2.imwrite(str(out_path), grid)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
