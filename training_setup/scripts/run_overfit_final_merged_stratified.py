#!/usr/bin/env python3
import argparse
import os
import random
import runpy
import sys
from pathlib import Path

import yaml

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

try:
    import numpy as np  # type: ignore
except Exception:
    np = None


def _load_names_list(data_yaml: Path):
    data = yaml.safe_load(data_yaml.read_text())
    names = data.get("names", [])
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)


def _ensure_overfit_yaml(dataset_root: Path, sample_count: int, seed: int) -> Path:
    src_yaml = dataset_root / "data.yaml"
    if not src_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml at {src_yaml}")

    names = _load_names_list(src_yaml)
    if not names:
        raise ValueError(f"No class names found in {src_yaml}")

    train_txt = dataset_root / "train.txt"
    if not train_txt.exists():
        raise FileNotFoundError(f"Missing train.txt at {train_txt}")

    all_imgs = [line.strip() for line in train_txt.read_text().splitlines() if line.strip()]
    if not all_imgs:
        raise ValueError("train.txt is empty")

    rng = random.Random(seed)
    if sample_count >= len(all_imgs):
        picked = list(all_imgs)
    else:
        picked = rng.sample(all_imgs, sample_count)

    overfit_train = dataset_root / "overfit_train.txt"
    overfit_val = dataset_root / "overfit_val.txt"
    overfit_train.write_text("\n".join(picked) + "\n")
    overfit_val.write_text("\n".join(picked) + "\n")

    out_yaml = dataset_root / "data_overfit.yaml"
    payload = {
        "path": str(dataset_root),
        "train": str(overfit_train),
        "val": str(overfit_val),
        "nc": len(names),
        "names": names,
    }
    out_yaml.write_text(yaml.safe_dump(payload, sort_keys=False))
    return out_yaml


def _load_label_file(img_path: Path):
    lbl_path = img_path
    if "images" in img_path.parts:
        idx = img_path.parts.index("images")
        lbl_path = Path(*img_path.parts[:idx], "labels", *img_path.parts[idx + 1 :]).with_suffix(".txt")
    else:
        lbl_path = img_path.with_suffix(".txt")
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:5])
        boxes.append((cls, x, y, w, h))
    return boxes


def _draw_boxes(img, boxes, names, line_width=2):
    h, w = img.shape[:2]
    for cls, x, y, bw, bh in boxes:
        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), line_width)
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


def _make_grid(images, cols=3):
    if not images:
        return None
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
        grid[r * target_h : (r + 1) * target_h, c * target_w : (c + 1) * target_w] = img
    return grid


def _log_pretrain_visuals(mlflow, run_dir: Path, data_yaml: Path, img_paths: list[str], sample_count: int, line_width: int):
    if cv2 is None or np is None:
        return
    names_list = _load_names_list(data_yaml)
    names = {i: n for i, n in enumerate(names_list)}
    pre_dir = run_dir / "pretrain"
    pre_dir.mkdir(parents=True, exist_ok=True)

    picked = img_paths[:]
    random.Random(0).shuffle(picked)
    picked = picked[:sample_count]

    rendered = []
    for p in picked:
        img_path = Path(p)
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        boxes = _load_label_file(img_path)
        img = _draw_boxes(img, boxes, names, line_width=line_width)
        rendered.append(img)

    grid = _make_grid(rendered, cols=3)
    if grid is None:
        return
    out_path = pre_dir / "overfit_samples.jpg"
    cv2.imwrite(str(out_path), grid)
    mlflow.log_artifact(str(out_path), artifact_path="pretrain")
    mlflow.log_artifact(str(data_yaml), artifact_path="pretrain")


def main():
    ap = argparse.ArgumentParser(description="Overfit sanity check on a tiny subset (true-overfit mode)")
    ap.add_argument(
        "--data-root",
        default="/home/ec2-user/data_cleaning_website/Final_merged_stratified_split_yolo_format_dataset",
        help="Dataset root folder",
    )
    ap.add_argument("--sample-count", type=int, default=10, help="Number of images to overfit on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--experiment-name", default="overfit_final_merged_stratified", help="MLflow experiment")
    ap.add_argument("--run-name", default="overfit_true_v1", help="Run name")
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    ap.add_argument("--project", default="runs/overfit_final_merged", help="Ultralytics project dir")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=None, help="Defaults to sample-count if not set")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")

    # TRUE OVERFIT: fewer workers is usually more deterministic
    ap.add_argument("--workers", type=int, default=0)

    # TRUE OVERFIT: default to NO resume to avoid continuing a previous run accidentally
    ap.add_argument("--resume", choices=["auto", "true", "false"], default="false")

    ap.add_argument("--log-visuals-every", type=int, default=5)
    ap.add_argument("--visuals-per-class-count", type=int, default=1)

    # This only affects your visual logging, not the main eval metrics
    ap.add_argument("--visuals-pred-conf", type=float, default=0.001)

    ap.add_argument("--class-groups", default="configs/class_groups.yaml")
    ap.add_argument("--class-group", default="all", choices=["all", "hud", "ui", "other"])
    ap.add_argument("--pretrain-sample-count", type=int, default=12)
    ap.add_argument("--line-width", type=int, default=2)

    # TRUE OVERFIT: default ui_aug OFF, custom albu OFF
    ap.add_argument("--ui-aug", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--no-custom-albu", action=argparse.BooleanOptionalAction, default=True)

    args = ap.parse_args()
    if args.batch is None:
        args.batch = args.sample_count

    # --- Determinism knobs (helps debug overfit) ---
    random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    # If your train.py uses torch, it should read this seed and set deterministic flags too.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    dataset_root = Path(args.data_root).expanduser().resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    data_yaml = _ensure_overfit_yaml(dataset_root, args.sample_count, args.seed)

    root_dir = Path(__file__).resolve().parents[1]
    class_groups = Path(args.class_groups)
    if not class_groups.is_absolute():
        class_groups = root_dir / class_groups

    os.environ["MLFLOW_TRACKING_URI"] = args.tracking_uri
    os.environ["MLFLOW_EXPERIMENT_NAME"] = args.experiment_name
    os.environ["MLFLOW_RUN"] = args.run_name
    os.environ.setdefault("MLFLOW_DISABLE_TRACING", "1")

    run_dir = root_dir / args.project / args.run_name
    last_weights = run_dir / "weights" / "last.pt"
    model_path = args.model
    resume_flag = False
    if args.resume == "true":
        resume_flag = True
        if last_weights.exists():
            model_path = str(last_weights)
    elif args.resume == "auto":
        if last_weights.exists():
            resume_flag = True
            model_path = str(last_weights)

    import mlflow  # type: ignore

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    train_py = Path(__file__).resolve().parent / "train.py"

    argv = [
        str(train_py),
        "--data",
        str(data_yaml),
        "--model",
        str(model_path),
        "--epochs",
        str(args.epochs),
        "--batch",
        str(args.batch),
        "--imgsz",
        str(args.imgsz),
        "--device",
        str(args.device),
        "--workers",
        str(args.workers),
        "--project",
        str(args.project),
        "--name",
        str(args.run_name),
        "--log-visuals-every",
        str(args.log_visuals_every),
        "--visuals-per-class-count",
        str(args.visuals_per_class_count),
        "--visuals-pred-conf",
        str(args.visuals_pred_conf),
        "--class-groups",
        str(class_groups),
        "--visuals-class-group",
        str(args.class_group),
        "--seed",
        str(args.seed),
    ]

    # TRUE OVERFIT: explicitly force augmentation behavior (assumes train.py uses BooleanOptionalAction too)
    if args.ui_aug:
        argv.append("--ui-aug")
    else:
        argv.append("--no-ui-aug")

    if args.no_custom_albu:
        argv.append("--no-custom-albu")

    if resume_flag:
        argv.append("--resume")

    # Pretrain visualization (labels overlaid) logged to MLflow
    img_paths = [line.strip() for line in (dataset_root / "overfit_train.txt").read_text().splitlines() if line.strip()]

    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(
            {
                "overfit_sample_count": args.sample_count,
                "overfit_seed": args.seed,
                "overfit_epochs": args.epochs,
                "true_overfit_ui_aug": args.ui_aug,
                "true_overfit_workers": args.workers,
                "true_overfit_resume": args.resume,
            }
        )
        _log_pretrain_visuals(
            mlflow,
            run_dir=run_dir,
            data_yaml=data_yaml,
            img_paths=img_paths,
            sample_count=min(args.pretrain_sample_count, len(img_paths)),
            line_width=args.line_width,
        )

        sys.argv = argv
        runpy.run_path(str(train_py), run_name="__main__")


if __name__ == "__main__":
    main()
