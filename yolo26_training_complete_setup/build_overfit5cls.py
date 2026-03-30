from __future__ import annotations

from pathlib import Path
from collections import Counter
import random
import shutil
import yaml

BASE = Path('/home/ec2-user/model_training/data/data_20_11_25')
TRAIN_LIST = BASE / 'train_abs.txt'
OUT_ROOT = Path('/home/ec2-user/model_training/yolo26_training_complete_setup/overfit5cls')
OUT_IMAGES = OUT_ROOT / 'images'
OUT_LABELS = OUT_ROOT / 'labels'
OUT_TRAIN = OUT_ROOT / 'train.txt'
OUT_VAL = OUT_ROOT / 'val.txt'
OUT_YAML = Path('/home/ec2-user/model_training/yolo26_training_complete_setup/overfit5cls.yaml')

TARGET_IMAGES = 20
SEED = 42


def img_to_label(img_path: Path) -> Path:
    return Path(str(img_path).replace('/images/', '/labels/')).with_suffix('.txt')


def main() -> None:
    lines = [l.strip() for l in TRAIN_LIST.read_text().splitlines() if l.strip()]

    cnt = Counter()
    img_to_classes: dict[Path, list[int]] = {}

    for img_path in lines:
        img = Path(img_path)
        label = img_to_label(img)
        if not label.exists():
            continue
        classes = []
        for ln in label.read_text().splitlines():
            parts = ln.strip().split()
            if len(parts) != 5:
                continue
            cls = int(float(parts[0]))
            classes.append(cls)
            cnt[cls] += 1
        img_to_classes[img] = classes

    top5 = [c for c, _ in cnt.most_common(5)]
    top5_set = set(top5)
    print('Top-5 classes:', top5)

    # Relaxed: keep images that contain at least one of top-5 classes
    candidates = [img for img, classes in img_to_classes.items() if any(c in top5_set for c in classes)]
    print('Candidate images:', len(candidates))

    random.seed(SEED)
    sample = candidates if len(candidates) <= TARGET_IMAGES else random.sample(candidates, TARGET_IMAGES)

    # Load names from data_ultra.yaml
    data_ultra = BASE / 'data_ultra.yaml'
    cfg = yaml.safe_load(data_ultra.read_text())
    names = cfg['names']
    new_names = [names[c] for c in top5]

    # Prepare output dirs
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUT_LABELS.mkdir(parents=True, exist_ok=True)

    class_map = {old: new for new, old in enumerate(top5)}

    kept_images = []
    skipped = 0

    for img in sample:
        label = img_to_label(img)
        if not label.exists():
            skipped += 1
            continue
        # Filter and remap labels to top5
        new_lines = []
        for ln in label.read_text().splitlines():
            parts = ln.strip().split()
            if len(parts) != 5:
                continue
            cls = int(float(parts[0]))
            if cls not in top5_set:
                continue
            new_cls = class_map[cls]
            new_lines.append(' '.join([str(new_cls)] + parts[1:]))
        if not new_lines:
            skipped += 1
            continue

        # Copy image and write label
        dst_img = OUT_IMAGES / img.name
        dst_lbl = OUT_LABELS / label.name
        shutil.copy2(img, dst_img)
        dst_lbl.write_text('\n'.join(new_lines) + '\n')
        kept_images.append(dst_img)

    OUT_TRAIN.write_text('\n'.join(str(p) for p in kept_images) + '\n')
    OUT_VAL.write_text('\n'.join(str(p) for p in kept_images) + '\n')

    out_yaml = {
        'path': str(OUT_ROOT),
        'train': str(OUT_TRAIN),
        'val': str(OUT_VAL),
        'nc': len(new_names),
        'names': new_names,
    }
    OUT_YAML.write_text(yaml.safe_dump(out_yaml, sort_keys=False))

    print('Kept images:', len(kept_images))
    print('Skipped:', skipped)
    print('Wrote:', OUT_YAML)


if __name__ == '__main__':
    main()
