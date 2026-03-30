from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

LIST_FILE = Path("/home/ec2-user/model_training/yolo26_training_complete_setup/overfit5/train.txt")
OUT_DIR = Path("/home/ec2-user/model_training/yolo26_training_complete_setup/overfit5_labels_vis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Try to load a default font (safe fallback)
try:
    FONT = ImageFont.load_default()
except Exception:
    FONT = None


def img_to_label(img_path: Path) -> Path:
    parts = list(img_path.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
    label = Path(*parts).with_suffix(".txt")
    return label


def draw_labels(img_path: Path) -> None:
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)

    label_path = img_to_label(img_path)
    if not label_path.exists():
        print(f"missing label: {label_path}")
        return

    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls, xc, yc, bw, bh = map(float, parts)
        # YOLO normalized xywh -> pixel xyxy
        x1 = (xc - bw / 2.0) * w
        y1 = (yc - bh / 2.0) * h
        x2 = (xc + bw / 2.0) * w
        y2 = (yc + bh / 2.0) * h
        # clamp
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        # draw
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
        if FONT:
            draw.text((x1 + 2, y1 + 2), str(int(cls)), fill=(255, 255, 0), font=FONT)

    out_path = OUT_DIR / img_path.name
    img.save(out_path)


if __name__ == "__main__":
    lines = [l.strip() for l in LIST_FILE.read_text().splitlines() if l.strip()]
    print(f"Rendering {len(lines)} images...")
    for p in lines:
        draw_labels(Path(p))
    print(f"Saved to: {OUT_DIR}")
