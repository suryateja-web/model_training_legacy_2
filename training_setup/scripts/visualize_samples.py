#!/usr/bin/env python3
import argparse
import random
from pathlib import Path
import yaml
import cv2
import numpy as np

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
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:5])
        boxes.append((cls, x, y, w, h))
    return boxes


def draw_boxes(img, boxes, names, line_width=2, hide_labels=False):
    h, w = img.shape[:2]
    for cls, x, y, bw, bh in boxes:
        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), line_width)
        if not hide_labels:
            label = names.get(cls, str(cls))
            cv2.putText(
                img,
                label,
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                max(1, line_width // 2),
            )
    return img


def make_grid(images, cols=3):
    if not images:
        return None
    # Normalize all images to the same size for clean grid stitching
    target_h, target_w = images[0].shape[:2]
    norm = []
    for img in images:
        if img.shape[:2] != (target_h, target_w):
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        norm.append(img)
    rows = (len(norm) + cols - 1) // cols
    grid = np.zeros((rows * target_h, cols * target_w, 3), dtype=np.uint8)
    for i, img in enumerate(norm):
        r, c = divmod(i, cols)
        grid[r*target_h:(r+1)*target_h, c*target_w:(c+1)*target_w] = img
    return grid


def main():
    ap = argparse.ArgumentParser(description="Visualize labeled samples")
    ap.add_argument("--data", required=True, help="Dataset yaml")
    ap.add_argument("--split", default="train", choices=["train","val"], help="Split to visualize")
    ap.add_argument("--count", type=int, default=9)
    ap.add_argument("--out", default="reports/samples.jpg")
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
    random.shuffle(images)
    images = images[:args.count]

    rendered = []
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        label_path = label_dir / f"{img_path.stem}.txt"
        boxes = load_labels(label_path)
        if allowed_ids is not None:
            boxes = [b for b in boxes if b[0] in allowed_ids]
        img = draw_boxes(
            img,
            boxes,
            names,
            line_width=args.line_width,
            hide_labels=args.hide_labels,
        )
        rendered.append(img)

    grid = make_grid(rendered, cols=3)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if grid is not None:
        cv2.imwrite(str(out_path), grid)
        print(f"Wrote {out_path}")
    else:
        print("No images rendered")


if __name__ == "__main__":
    main()
