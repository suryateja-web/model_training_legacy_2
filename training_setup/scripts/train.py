#!/usr/bin/env python3
import argparse
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from ultralytics import YOLO

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

try:
    import numpy as np  # type: ignore
except Exception:
    np = None

try:
    import torch  # type: ignore
except Exception:
    torch = None

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _try_import_mlflow():
    try:
        import mlflow  # type: ignore
    except Exception:
        return None
    return mlflow


def _enable_mlflow_system_metrics(mlflow):
    if not mlflow or not hasattr(mlflow, "enable_system_metrics_logging"):
        return
    try:
        import psutil  # noqa: F401
    except Exception:
        print("[mlflow] psutil not available; system metrics may be missing")
        return
    try:
        import pynvml  # noqa: F401
    except Exception:
        # GPU metrics won't be available without pynvml, CPU metrics still work
        pass
    try:
        mlflow.enable_system_metrics_logging()
    except Exception as e:
        print(f"[mlflow] Failed to enable system metrics: {e}")


def _try_setup_tracing(mlflow):
    if not mlflow or not hasattr(mlflow, "trace"):
        return None, None
    # Allow disabling tracing via env for non-LLM UI preference
    disable_flag = os.getenv("MLFLOW_DISABLE_TRACING", "").lower() in {"1", "true", "yes"}
    enable_flag = os.getenv("MLFLOW_ENABLE_TRACING", "").lower()
    if disable_flag or enable_flag in {"0", "false", "no"}:
        return None, None
    try:
        from mlflow.entities.span import SpanType
    except Exception:
        SpanType = None
    try:
        from mlflow.tracing import provider

        provider.enable()
    except Exception as e:
        print(f"[mlflow] Tracing enable failed: {e}")

    def _trace_event(name: str, span_type=None, attributes=None, output=None):
        if not hasattr(mlflow, "trace"):
            return
        attrs = attributes or {}
        st = span_type if span_type is not None else "TASK"
        try:
            @mlflow.trace(name=name, span_type=st, attributes=attrs)
            def _event():
                return output if output is not None else {"ok": True}

            _event()
        except Exception as e:
            print(f"[mlflow][trace] {name} failed: {e}")

    return _trace_event, SpanType


def _mlflow_log_params(mlflow, params: dict):
    if not mlflow or mlflow.active_run() is None:
        return
    try:
        mlflow.log_params(params)
    except Exception as e:
        print(f"[mlflow] Failed to log params: {e}")


def _count_images_in_dir(path: Path) -> int:
    if not path.exists():
        return 0
    return len([p for p in path.rglob("*") if p.suffix.lower() in IMG_EXTS])


def _log_run_artifacts(mlflow, trainer):
    if not mlflow or mlflow.active_run() is None:
        return
    try:
        save_dir = Path(trainer.save_dir)
        weights_dir = save_dir / "weights"
        artifacts = []

        # Core results
        for name in [
            "results.csv",
            "results.png",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
            "labels.jpg",
            "labels_correlogram.jpg",
            "PR_curve.png",
            "P_curve.png",
            "R_curve.png",
            "F1_curve.png",
            "args.yaml",
        ]:
            p = save_dir / name
            if p.exists():
                artifacts.append(p)

        # Weights
        for name in ["last.pt", "best.pt"]:
            p = weights_dir / name
            if p.exists():
                artifacts.append(p)

        if artifacts:
            for p in artifacts:
                _log_mlflow(mlflow, p, artifact_path="artifacts")
    except Exception as e:
        print(f"[mlflow] Failed to log run artifacts: {e}")


def _try_import_wandb():
    try:
        import wandb  # type: ignore
    except Exception:
        return None
    return wandb


def _wandb_ready(wandb):
    if not wandb:
        return False
    if not hasattr(wandb, "log") or not hasattr(wandb, "Image"):
        return False
    if hasattr(wandb, "run") and wandb.run is None:
        return False
    return True


def _log_wandb(wandb, key, images, step):
    if not _wandb_ready(wandb):
        return False
    if not images:
        return False
    if isinstance(images, (str, Path)):
        wandb.log({key: wandb.Image(str(images))}, step=step)
    else:
        wandb.log({key: [wandb.Image(str(p)) for p in images]}, step=step)
    return True


def _log_mlflow(mlflow, path, artifact_path=None):
    if not mlflow or mlflow.active_run() is None:
        return
    if path is None:
        return
    if isinstance(path, (str, Path)):
        mlflow.log_artifact(str(path), artifact_path=artifact_path)
    else:
        for p in path:
            mlflow.log_artifact(str(p), artifact_path=artifact_path)


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _resolve_split_path(root: Path, split_val: str) -> Path:
    split_path = Path(split_val)
    return split_path if split_path.is_absolute() else root / split_path


def _pick_preview_images(data_yaml: Path, count: int) -> list[str]:
    cfg = _load_yaml(data_yaml)
    root = Path(cfg.get("path", "")).expanduser().resolve() if cfg.get("path") else Path(".").resolve()
    split_val = cfg.get("val") or cfg.get("valid") or cfg.get("test") or cfg.get("train")
    if not split_val:
        return []
    img_dir = _resolve_split_path(root, split_val)
    images = [p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
    if not images:
        return []
    images.sort()
    if len(images) <= count:
        return [str(p) for p in images]
    rng = random.Random(0)
    return [str(p) for p in rng.sample(images, count)]


def _pick_images_for_split(data_yaml: Path, split: str, count: int) -> list[str]:
    cfg = _load_yaml(data_yaml)
    root = Path(cfg.get("path", "")).expanduser().resolve() if cfg.get("path") else Path(".").resolve()
    split_val = cfg.get(split)
    if not split_val:
        return []
    img_dir = _resolve_split_path(root, split_val)
    images = [p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
    if not images:
        return []
    images.sort()
    if len(images) <= count:
        return [str(p) for p in images]
    rng = random.Random(0)
    return [str(p) for p in rng.sample(images, count)]


def _pick_images_per_class(data_yaml: Path, split: str, per_class: int) -> list[str]:
    if per_class <= 0:
        return []
    cfg = _load_yaml(data_yaml)
    root = Path(cfg.get("path", "")).expanduser().resolve() if cfg.get("path") else Path(".").resolve()
    split_val = cfg.get(split)
    if not split_val:
        return []
    img_dir = _resolve_split_path(root, split_val)
    labels_dir = _labels_dir_from_images_dir(img_dir)
    if not labels_dir.exists():
        return []
    names = _load_names_list(data_yaml)
    num_classes = len(names)
    class_to_imgs = {i: [] for i in range(num_classes)}

    for lbl_path in _iter_label_files(labels_dir):
        rel = lbl_path.relative_to(labels_dir)
        stem = rel.with_suffix("")
        img_path = None
        for ext in IMG_EXTS:
            candidate = (img_dir / stem).with_suffix(ext)
            if candidate.exists():
                img_path = candidate
                break
        if img_path is None:
            continue
        labels = _read_label_file(lbl_path)
        for cls_id, *_ in labels:
            if cls_id in class_to_imgs:
                class_to_imgs[cls_id].append(str(img_path))

    rng = random.Random(0)
    selected = set()
    for cls_id in range(num_classes):
        imgs = class_to_imgs.get(cls_id) or []
        if not imgs:
            continue
        if len(imgs) <= per_class:
            chosen = imgs
        else:
            chosen = rng.sample(imgs, per_class)
        selected.update(chosen)

    return sorted(selected)


def _load_names_list(data_yaml: Path) -> list[str]:
    data = _load_yaml(data_yaml)
    names = data.get("names", {})
    if isinstance(names, dict):
        return [names[i] for i in sorted(names.keys())]
    if isinstance(names, list):
        return names
    return []


def _labels_dir_from_images_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        return Path(*parts)
    return images_dir.parent.parent / "labels" / images_dir.name


def _iter_label_files(labels_dir: Path):
    if not labels_dir.exists():
        return []
    return [p for p in labels_dir.rglob("*.txt")]


def _read_label_file(path: Path):
    rows = []
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:5])
            rows.append((cls_id, x, y, w, h))
    except Exception:
        return []
    return rows


def _compute_class_counts(data_yaml: Path):
    cfg = _load_yaml(data_yaml)
    root = Path(cfg.get("path", "")).expanduser().resolve() if cfg.get("path") else Path(".").resolve()
    names = _load_names_list(data_yaml)
    class_counts = {"train": [0] * len(names), "val": [0] * len(names)}
    for split in ("train", "val"):
        split_val = cfg.get(split)
        if not split_val:
            continue
        img_dir = _resolve_split_path(root, split_val)
        lbl_dir = _labels_dir_from_images_dir(img_dir)
        for lbl in _iter_label_files(lbl_dir):
            for cls_id, *_ in _read_label_file(lbl):
                if 0 <= cls_id < len(names):
                    class_counts[split][cls_id] += 1
    return names, class_counts


def _save_csv(path: Path, headers: list[str], rows: list[list]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        f.write(",".join(headers) + "\n")
        for row in rows:
            f.write(",".join(str(x) for x in row) + "\n")


def _save_image(path: Path, img) -> bool:
    if cv2 is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(path), img)


def _tensor_to_uint8(img_tensor):
    if torch is None or np is None:
        return None
    if isinstance(img_tensor, torch.Tensor):
        img = img_tensor.detach().cpu().float()
        if img.ndim == 3:
            img = img.unsqueeze(0)
        img = img[0]
        if img.max() <= 1.0:
            img = img * 255.0
        img = img.clamp(0, 255).byte().permute(1, 2, 0).numpy()
        return img
    return None


def _draw_boxes(img, bboxes, labels=None, color=(0, 255, 0), width=1):
    if cv2 is None or np is None:
        return img
    out = img.copy()
    h, w = out.shape[:2]
    for i, (x, y, bw, bh) in enumerate(bboxes):
        x1 = int(max(0, x - bw / 2))
        y1 = int(max(0, y - bh / 2))
        x2 = int(min(w - 1, x + bw / 2))
        y2 = int(min(h - 1, y + bh / 2))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, width)
        if labels is not None and i < len(labels):
            cv2.putText(
                out,
                str(labels[i]),
                (x1, max(0, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )
    return out


def _xywh_to_xyxy(box, img_w, img_h):
    x, y, bw, bh = box
    x1 = max(0.0, x - bw / 2.0) * img_w
    y1 = max(0.0, y - bh / 2.0) * img_h
    x2 = min(1.0, x + bw / 2.0) * img_w
    y2 = min(1.0, y + bh / 2.0) * img_h
    return (x1, y1, x2, y2)


def _iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    return inter / float(area_a + area_b - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser(description="Train Ultralytics YOLO11n on custom data")
    ap.add_argument("--data", required=True, help="Dataset yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="Base model or YAML")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="CUDA device or cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", default="runs/rooter")
    ap.add_argument("--name", default="yolo11n_custom")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--rect", action="store_true", help="Rectangular training")
    ap.add_argument("--amp", action="store_true", help="Enable mixed precision (AMP)")
    ap.add_argument("--exist-ok", action="store_true")
    ap.add_argument(
        "--class-groups",
        default="configs/class_groups.yaml",
        help="Class group YAML for HUD/UI overlay-aware augmentations",
    )
    ap.add_argument("--no-custom-albu", action="store_true", help="Disable custom Albumentations pipeline")
    ap.add_argument(
        "--albu-p",
        type=float,
        default=0.8,
        help="Probability to apply the custom Albumentations pipeline (0-1)",
    )
    ap.add_argument(
        "--ui-aug",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="UI/HUD friendly defaults (disables mosaic/mixup/cutmix and large geometry)",
    )
    ap.add_argument("--seed", type=int, default=0, help="Random seed (0 disables)")
    ap.add_argument(
        "--log-visuals",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Log aug/batch/prediction visuals to W&B and MLflow (default: on)",
    )
    ap.add_argument("--log-visuals-every", type=int, default=1, help="Epoch interval for prediction visuals")
    ap.add_argument("--visuals-aug-count", type=int, default=4, help="Augmentation preview samples")
    ap.add_argument("--visuals-sample-count", type=int, default=9, help="Dataset preview samples")
    ap.add_argument("--visuals-pred-count", type=int, default=6, help="Prediction preview samples")
    ap.add_argument("--visuals-pred-conf", type=float, default=0.25)
    ap.add_argument("--visuals-pred-iou", type=float, default=0.1)
    ap.add_argument("--train-sample-count", type=int, default=8, help="Raw train images to log per epoch")
    ap.add_argument("--val-sample-count", type=int, default=8, help="Val prediction images to log per epoch")
    ap.add_argument(
        "--visuals-per-class-count",
        type=int,
        default=0,
        help="If >0, log at least N val images per class in visuals (overrides val-sample-count)",
    )
    ap.add_argument("--fpfn-sample-count", type=int, default=6, help="FP/FN examples to log per epoch")
    ap.add_argument("--aug-catalog-every", type=int, default=1, help="Epoch interval for aug catalog samples")
    ap.add_argument("--confusion-every", type=int, default=1, help="Epoch interval for confusion matrix logging")
    ap.add_argument(
        "--per-class-metrics",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Log per-class metrics as CSV every epoch (default: on)",
    )
    ap.add_argument("--rare-class-threshold", type=int, default=5, help="Rare class count threshold")
    ap.add_argument("--resume", action="store_true", help="Resume training (restore optimizer/state if available)")
    ap.add_argument(
        "--stop-file",
        default="/tmp/stop_training",
        help="If this file exists, training stops after the current epoch",
    )
    ap.add_argument(
        "--visuals-class-group",
        default="all",
        choices=["all", "hud", "ui", "other"],
        help="Filter boxes in previews",
    )
    ap.add_argument("--visuals-line-width", type=int, default=2, help="Bounding box line width in previews")
    ap.add_argument("--visuals-hide-labels", action="store_true", help="Hide class labels in previews")
    args = ap.parse_args()

    if args.seed and args.seed > 0:
        random.seed(args.seed)
        if np is not None:
            np.random.seed(args.seed)
        if torch is not None:
            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)

    mlflow = _try_import_mlflow()
    _enable_mlflow_system_metrics(mlflow)
    trace_event, SpanType = _try_setup_tracing(mlflow)

    if not args.no_custom_albu:
        # Ensure our custom Albumentations pipeline is used by Ultralytics
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        os.environ["ULTRA_DATA_YAML"] = str(Path(args.data).resolve())
        os.environ["ULTRA_CLASS_GROUPS"] = str(Path(args.class_groups).resolve())
        os.environ["ULTRA_ALBU_P"] = str(args.albu_p)
        from custom_albumentations import patch_ultralytics_albumentations

        patch_ultralytics_albumentations()

    ui_overrides = {}
    if args.ui_aug:
        ui_overrides = dict(
            mosaic=0.0,
            mixup=0.0,
            cutmix=0.0,
            copy_paste=0.0,
            degrees=0.0,
            shear=0.0,
            perspective=0.0,
            translate=0.02,
            scale=0.05,
            fliplr=0.0,
            flipud=0.0,
            hsv_h=0.01,
            hsv_s=0.1,
            hsv_v=0.1,
        )

    model = YOLO(args.model)

    if args.log_visuals:
        wandb = _try_import_wandb()
        visuals_dir = None
        pending_wandb = {}

        train_samples = _pick_images_for_split(Path(args.data), "train", args.train_sample_count)
        if args.visuals_per_class_count > 0:
            val_samples = _pick_images_per_class(Path(args.data), "val", args.visuals_per_class_count)
        else:
            val_samples = _pick_images_for_split(Path(args.data), "val", args.val_sample_count)
        fpfn_samples = val_samples[: max(1, args.fpfn_sample_count)]
        aug_base = train_samples[0] if train_samples else (val_samples[0] if val_samples else None)

        names = _load_names_list(Path(args.data))
        name_to_id = {n: i for i, n in enumerate(names)}
        hud_names = set()
        ui_names = set()
        try:
            groups = _load_yaml(Path(args.class_groups))
            hud_names = set(groups.get("hud_transparent", []))
            ui_names = set(groups.get("ui_opaque", []))
        except Exception:
            pass
        hud_ids = {name_to_id[n] for n in hud_names if n in name_to_id}
        ui_ids = {name_to_id[n] for n in ui_names if n in name_to_id}

        def _flush_pending_wandb(trainer):
            if not pending_wandb:
                return
            step = getattr(trainer, "epoch", 0)
            for key, path in list(pending_wandb.items()):
                if _log_wandb(wandb, key, path, step=step):
                    pending_wandb.pop(key, None)

        def _get_weight_path(trainer):
            if hasattr(trainer, "last") and Path(trainer.last).exists():
                return Path(trainer.last)
            if hasattr(trainer, "best") and Path(trainer.best).exists():
                return Path(trainer.best)
            return None

        def _log_train_samples(trainer):
            nonlocal visuals_dir
            if not train_samples:
                return
            if visuals_dir is None:
                visuals_dir = Path(trainer.save_dir) / "visuals"
                visuals_dir.mkdir(parents=True, exist_ok=True)
            step = int(getattr(trainer, "epoch", 0))
            out_dir = visuals_dir / "train_samples" / f"epoch_{step:03d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                for p in train_samples:
                    dst = out_dir / Path(p).name
                    if not dst.exists():
                        shutil.copy2(p, dst)
                imgs = sorted(out_dir.glob("*.jpg"))
                if imgs:
                    _log_wandb(wandb, f"train_samples_{step}", imgs, step=step)
                    _log_mlflow(mlflow, imgs, artifact_path=f"visuals/train_samples/epoch_{step:03d}")
            except Exception as e:
                print(f"[visuals] Failed train samples: {e}")

        def _log_aug_catalog(trainer):
            nonlocal visuals_dir
            if aug_base is None or cv2 is None:
                return
            step = int(getattr(trainer, "epoch", 0))
            if step % max(1, args.aug_catalog_every) != 0:
                return
            if visuals_dir is None:
                visuals_dir = Path(trainer.save_dir) / "visuals"
                visuals_dir.mkdir(parents=True, exist_ok=True)
            try:
                import albumentations as A  # type: ignore
            except Exception as e:
                print(f"[visuals] Albumentations unavailable: {e}")
                return
            img = cv2.imread(aug_base)
            if img is None:
                return
            out_dir = visuals_dir / "aug_catalog" / f"epoch_{step:03d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            _save_image(out_dir / "original.jpg", img)

            transforms = {
                "compression.jpg": A.ImageCompression(quality_range=(45, 95), p=1.0),
                "downscale.jpg": A.Downscale(scale_range=(0.6, 0.95), p=1.0),
                "gaussian_blur.jpg": A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                "motion_blur.jpg": A.MotionBlur(blur_limit=(3, 5), p=1.0),
                "gauss_noise.jpg": A.GaussNoise(std_range=(0.005, 0.03), p=1.0),
                "brightness_contrast.jpg": A.RandomBrightnessContrast(
                    brightness_limit=0.08, contrast_limit=0.08, p=1.0
                ),
                "gamma.jpg": A.RandomGamma(gamma_limit=(95, 105), p=1.0),
                "sharpen.jpg": A.Sharpen(alpha=(0.05, 0.2), lightness=(0.8, 1.2), p=1.0),
                "ui_translate_scale.jpg": A.ShiftScaleRotate(
                    shift_limit=0.02, scale_limit=0.05, rotate_limit=0, border_mode=cv2.BORDER_CONSTANT, p=1.0
                ),
                "ui_hsv.jpg": A.HueSaturationValue(hue_shift_limit=1, sat_shift_limit=20, val_shift_limit=20, p=1.0),
            }
            for name, t in transforms.items():
                try:
                    aug = t(image=img)["image"]
                    _save_image(out_dir / name, aug)
                except Exception as e:
                    print(f"[visuals] Aug {name} failed: {e}")

            # ROI samples
            lbl_path = Path(aug_base)
            if "images" in lbl_path.parts:
                idx = lbl_path.parts.index("images")
                lbl_path = Path(*lbl_path.parts[:idx], "labels", *lbl_path.parts[idx + 1 :]).with_suffix(".txt")
            else:
                lbl_path = lbl_path.with_suffix(".txt")
            labels = _read_label_file(lbl_path)
            hud_box = None
            ui_box = None
            for cls_id, x, y, w, h in labels:
                if hud_box is None and cls_id in hud_ids:
                    hud_box = (x, y, w, h)
                if ui_box is None and cls_id in ui_ids:
                    ui_box = (x, y, w, h)
                if hud_box and ui_box:
                    break

            def _apply_roi(img_in, box, mode):
                if box is None:
                    return None
                h, w = img_in.shape[:2]
                x, y, bw, bh = box
                x1 = int(max(0, (x - bw / 2) * w))
                y1 = int(max(0, (y - bh / 2) * h))
                x2 = int(min(w - 1, (x + bw / 2) * w))
                y2 = int(min(h - 1, (y + bh / 2) * h))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    return None
                out = img_in.copy()
                roi = out[y1:y2, x1:x2]
                if mode == "contrast":
                    alpha = random.uniform(0.85, 1.15)
                    beta = random.uniform(-10, 10)
                    roi = cv2.convertScaleAbs(roi, alpha=alpha, beta=beta)
                elif mode == "blur":
                    k = random.choice([3, 5])
                    roi = cv2.GaussianBlur(roi, (k, k), 0)
                elif mode == "noise":
                    sigma = random.uniform(1.5, 4.0)
                    noise = np.random.normal(0, sigma, roi.shape).astype(np.float32)
                    roi = np.clip(roi.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                out[y1:y2, x1:x2] = roi
                return out

            if hud_box and np is not None:
                for mode in ("contrast", "blur", "noise"):
                    img_out = _apply_roi(img, hud_box, mode)
                    if img_out is not None:
                        _save_image(out_dir / f"hud_{mode}.jpg", img_out)
            if ui_box and np is not None:
                for mode in ("contrast", "noise"):
                    img_out = _apply_roi(img, ui_box, mode)
                    if img_out is not None:
                        _save_image(out_dir / f"ui_{mode}.jpg", img_out)

            imgs = sorted(out_dir.glob("*.jpg"))
            if imgs:
                _log_wandb(wandb, f"aug_catalog_{step}", imgs, step=step)
                _log_mlflow(mlflow, imgs, artifact_path=f"visuals/aug_catalog/epoch_{step:03d}")

        def _log_val_predictions(trainer):
            nonlocal visuals_dir
            if not val_samples:
                return
            step = int(getattr(trainer, "epoch", 0))
            total_epochs = getattr(trainer, "epochs", None)
            if step % max(1, args.log_visuals_every) != 0 and (total_epochs is None or step != (total_epochs - 1)):
                return
            if visuals_dir is None:
                visuals_dir = Path(trainer.save_dir) / "visuals"
                visuals_dir.mkdir(parents=True, exist_ok=True)
            weight_path = _get_weight_path(trainer)
            if weight_path is None:
                return
            try:
                predictor = YOLO(str(weight_path))
                pred_dir = visuals_dir / "val_preds" / f"epoch_{step:03d}"
                pred_dir.mkdir(parents=True, exist_ok=True)
                for img_path in val_samples:
                    res = predictor.predict(
                        source=[img_path],
                        imgsz=args.imgsz,
                        conf=args.visuals_pred_conf,
                        iou=args.visuals_pred_iou,
                        device="cpu",
                        verbose=False,
                        save=False,
                    )
                    if not res:
                        continue
                    plotted = res[0].plot(line_width=args.visuals_line_width, labels=not args.visuals_hide_labels)
                    _save_image(pred_dir / Path(img_path).name, plotted)
                pred_imgs = sorted(pred_dir.glob("*.jpg"))
                if pred_imgs:
                    _log_wandb(wandb, f"val_pred_epoch_{step}", pred_imgs, step=step)
                    _log_mlflow(mlflow, pred_imgs, artifact_path=f"visuals/val_preds/epoch_{step:03d}")
            except Exception as e:
                print(f"[visuals] Failed val predictions: {e}")

        def _log_fpfn_samples(trainer):
            nonlocal visuals_dir
            if not fpfn_samples or cv2 is None or np is None:
                return
            step = int(getattr(trainer, "epoch", 0))
            if step % max(1, args.log_visuals_every) != 0:
                return
            if visuals_dir is None:
                visuals_dir = Path(trainer.save_dir) / "visuals"
                visuals_dir.mkdir(parents=True, exist_ok=True)
            weight_path = _get_weight_path(trainer)
            if weight_path is None:
                return
            try:
                out_dir = visuals_dir / f"fpfn_epoch_{step:03d}"
                out_dir.mkdir(parents=True, exist_ok=True)
                predictor = YOLO(str(weight_path))
                for img_path in fpfn_samples:
                    img = cv2.imread(img_path)
                    if img is None:
                        continue
                    h, w = img.shape[:2]
                    lbl_path = Path(img_path)
                    if "images" in lbl_path.parts:
                        idx = lbl_path.parts.index("images")
                        lbl_path = Path(*lbl_path.parts[:idx], "labels", *lbl_path.parts[idx + 1 :]).with_suffix(".txt")
                    else:
                        lbl_path = lbl_path.with_suffix(".txt")
                    gt = _read_label_file(lbl_path)
                    gt_boxes = [(c, _xywh_to_xyxy((x, y, bw, bh), w, h)) for c, x, y, bw, bh in gt]

                    res = predictor.predict(
                        source=[img_path],
                        imgsz=args.imgsz,
                        conf=args.visuals_pred_conf,
                        iou=args.visuals_pred_iou,
                        device="cpu",
                        verbose=False,
                        save=False,
                    )
                    preds = []
                    if res and hasattr(res[0], "boxes") and res[0].boxes is not None:
                        boxes = res[0].boxes
                        for xyxy, cls_id, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
                            if float(conf) < args.visuals_pred_conf:
                                continue
                            preds.append((int(cls_id), tuple(map(float, xyxy))))

                    matched_gt = set()
                    fp_boxes = []
                    for cls_id, pbox in preds:
                        best_iou = 0.0
                        best_idx = -1
                        for i, (gcls, gbox) in enumerate(gt_boxes):
                            if gcls != cls_id:
                                continue
                            iou = _iou_xyxy(pbox, gbox)
                            if iou > best_iou:
                                best_iou = iou
                                best_idx = i
                        if best_iou >= 0.5 and best_idx >= 0:
                            matched_gt.add(best_idx)
                        else:
                            fp_boxes.append(pbox)

                    fn_boxes = [gbox for i, (_, gbox) in enumerate(gt_boxes) if i not in matched_gt]

                    vis = img.copy()
                    for x1, y1, x2, y2 in fp_boxes:
                        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                    for x1, y1, x2, y2 in fn_boxes:
                        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
                    _save_image(out_dir / Path(img_path).name, vis)

                imgs = sorted(out_dir.glob("*.jpg"))
                if imgs:
                    _log_wandb(wandb, f"fpfn_epoch_{step}", imgs, step=step)
                    _log_mlflow(mlflow, imgs, artifact_path=f"visuals/fpfn/epoch_{step:03d}")
            except Exception as e:
                print(f"[visuals] Failed FP/FN samples: {e}")

        model.add_callback("on_train_epoch_end", _flush_pending_wandb)
        model.add_callback("on_train_epoch_end", _log_train_samples)
        model.add_callback("on_train_epoch_end", _log_aug_catalog)
        model.add_callback("on_train_epoch_end", _log_val_predictions)
        model.add_callback("on_train_epoch_end", _log_fpfn_samples)

    if trace_event and SpanType:
        def _trace_train_start(trainer):
            attrs = {
                "epochs": int(getattr(trainer, "epochs", args.epochs)),
                "imgsz": int(getattr(trainer, "imgsz", args.imgsz)),
                "batch": int(getattr(trainer, "batch_size", args.batch)),
                "device": str(getattr(trainer, "device", args.device)),
            }
            trace_event("train_start", span_type=SpanType.WORKFLOW, attributes=attrs)

        def _trace_epoch_end(trainer):
            epoch = int(getattr(trainer, "epoch", 0))
            attrs = {"epoch": epoch}
            metrics = {}
            # Try to extract common metrics if available
            for key in ("box_loss", "cls_loss", "dfl_loss"):
                val = getattr(trainer, key, None)
                try:
                    if val is not None:
                        metrics[key] = float(val)
                except Exception:
                    pass
            trainer_metrics = getattr(trainer, "metrics", None)
            if isinstance(trainer_metrics, dict):
                for k, v in trainer_metrics.items():
                    if isinstance(v, (int, float)):
                        metrics[k] = float(v)
            if metrics:
                attrs.update(metrics)
            trace_event("train_epoch_end", span_type=SpanType.TASK, attributes=attrs)

        model.add_callback("on_train_start", _trace_train_start)
        model.add_callback("on_train_epoch_end", _trace_epoch_end)

    def _log_epoch_metrics(trainer):
        if not mlflow or mlflow.active_run() is None:
            return
        step = int(getattr(trainer, "epoch", 0))
        metrics = {}
        # Train losses
        for key in ("box_loss", "cls_loss", "dfl_loss"):
            val = getattr(trainer, key, None)
            try:
                if val is not None:
                    metrics[f"train/{key}"] = float(val)
            except Exception:
                pass

        # Val metrics
        metrics_obj = None
        validator = getattr(trainer, "validator", None)
        if validator is not None and hasattr(validator, "metrics"):
            metrics_obj = validator.metrics
        elif hasattr(trainer, "metrics"):
            metrics_obj = trainer.metrics
        if metrics_obj is not None:
            try:
                if hasattr(metrics_obj, "results_dict"):
                    metrics.update(metrics_obj.results_dict)
                elif isinstance(metrics_obj, dict):
                    for k, v in metrics_obj.items():
                        if isinstance(v, (int, float)):
                            metrics[k] = float(v)
            except Exception:
                pass

        # Learning rates
        opt = getattr(trainer, "optimizer", None)
        if opt is not None and hasattr(opt, "param_groups"):
            for i, group in enumerate(opt.param_groups):
                lr = group.get("lr", None)
                if lr is not None:
                    metrics[f"lr/group{i}"] = float(lr)

        if metrics:
            try:
                # Sanitize metric names for MLflow (no parentheses, etc.)
                import re

                def _sanitize_metric_name(name: str) -> str:
                    # Remove characters not allowed by MLflow metric naming
                    # Allowed: alphanumerics, underscore, dash, period, space, colon, slash
                    name = name.replace("(", "").replace(")", "")
                    return re.sub(r"[^0-9A-Za-z_\\-\\./ :]+", "", name)

                clean_metrics = {}
                for k, v in metrics.items():
                    nk = _sanitize_metric_name(k)
                    if not nk:
                        continue
                    # Avoid accidental collisions by preferring the first occurrence
                    if nk not in clean_metrics:
                        clean_metrics[nk] = v
                mlflow.log_metrics(clean_metrics, step=step)
            except Exception as e:
                print(f"[mlflow] Failed to log epoch metrics: {e}")

    def _log_per_class_metrics(trainer):
        if not args.per_class_metrics or not mlflow or mlflow.active_run() is None:
            return
        step = int(getattr(trainer, "epoch", 0))
        validator = getattr(trainer, "validator", None)
        metrics_obj = getattr(validator, "metrics", None) if validator is not None else None
        if metrics_obj is None or not hasattr(metrics_obj, "summary"):
            return
        try:
            rows = metrics_obj.summary()
            if not rows:
                return
            save_dir = Path(trainer.save_dir) / "visuals" / "per_class"
            save_dir.mkdir(parents=True, exist_ok=True)
            out_path = save_dir / f"per_class_epoch_{step:03d}.csv"
            headers = list(rows[0].keys())
            data_rows = [[r.get(h, "") for h in headers] for r in rows]
            _save_csv(out_path, headers, data_rows)
            _log_mlflow(mlflow, out_path, artifact_path=f"visuals/per_class/epoch_{step:03d}")
        except Exception as e:
            print(f"[visuals] Failed per-class metrics: {e}")

    def _log_confusion_matrix(trainer):
        if not mlflow or mlflow.active_run() is None:
            return
        step = int(getattr(trainer, "epoch", 0))
        if step % max(1, args.confusion_every) != 0:
            return
        validator = getattr(trainer, "validator", None)
        metrics_obj = getattr(validator, "metrics", None) if validator is not None else None
        cm = None
        if metrics_obj is not None and hasattr(metrics_obj, "confusion_matrix"):
            cm = metrics_obj.confusion_matrix
        elif validator is not None and hasattr(validator, "confusion_matrix"):
            cm = validator.confusion_matrix
        if cm is None or not hasattr(cm, "plot"):
            return
        try:
            save_dir = Path(trainer.save_dir) / "visuals" / "confusion" / f"epoch_{step:03d}"
            save_dir.mkdir(parents=True, exist_ok=True)
            cm.plot(save_dir=save_dir, normalize=True)
            imgs = sorted(save_dir.glob("*.png"))
            if imgs:
                _log_mlflow(mlflow, imgs, artifact_path=f"visuals/confusion/epoch_{step:03d}")
        except Exception as e:
            print(f"[visuals] Failed confusion matrix: {e}")

    model.add_callback("on_train_epoch_end", _log_epoch_metrics)
    model.add_callback("on_train_epoch_end", _log_per_class_metrics)
    model.add_callback("on_train_epoch_end", _log_confusion_matrix)

    def _maybe_stop(trainer):
        stop_path = Path(args.stop_file)
        if stop_path.exists():
            try:
                stop_path.unlink()
            except Exception:
                pass
            setattr(trainer, "stop", True)
            print(f"[train] Stop file detected. Stopping after epoch {getattr(trainer, 'epoch', '?')}.")

    model.add_callback("on_train_epoch_end", _maybe_stop)

    def _log_mlflow_metadata(trainer):
        # Log dataset + run params once MLflow run is active
        cfg = _load_yaml(Path(args.data))
        root = Path(cfg.get("path", "")).expanduser().resolve() if cfg.get("path") else Path(".").resolve()
        train_dir = _resolve_split_path(root, cfg.get("train", ""))
        val_dir = _resolve_split_path(root, cfg.get("val", ""))
        params = {
            "data": str(Path(args.data).resolve()),
            "model": args.model,
            "epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "device": args.device,
            "ui_aug": args.ui_aug,
            "custom_albu": not args.no_custom_albu,
            "albu_p": args.albu_p,
            "train_images": _count_images_in_dir(train_dir),
            "val_images": _count_images_in_dir(val_dir),
            "rare_class_threshold": args.rare_class_threshold,
        }
        if ui_overrides:
            for k, v in ui_overrides.items():
                params[f"ui_{k}"] = v
        _mlflow_log_params(mlflow, params)

        # Class distribution stats
        try:
            names, counts = _compute_class_counts(Path(args.data))
            if names:
                rows = []
                rare = []
                for i, name in enumerate(names):
                    t = counts["train"][i]
                    v = counts["val"][i]
                    rows.append([i, name, t, v])
                    if t < args.rare_class_threshold:
                        rare.append(name)
                stats_dir = Path(trainer.save_dir) / "stats"
                stats_dir.mkdir(parents=True, exist_ok=True)
                class_counts_path = stats_dir / "class_counts.csv"
                _save_csv(class_counts_path, ["class_id", "class_name", "train_count", "val_count"], rows)
                _log_mlflow(mlflow, class_counts_path, artifact_path="stats")
                rare_path = stats_dir / "rare_classes.txt"
                rare_path.write_text("\n".join(rare))
                _log_mlflow(mlflow, rare_path, artifact_path="stats")
        except Exception as e:
            print(f"[mlflow] Failed class stats: {e}")

        # Augmentation summary
        try:
            aug_summary = {
                "custom_albu_p": args.albu_p,
                "global": {
                    "compression_or_downscale_p": 0.4,
                    "blur_p": 0.2,
                    "gauss_noise_p": 0.2,
                    "brightness_contrast_p": 0.25,
                    "gamma_p": 0.2,
                    "sharpen_p": 0.08,
                },
                "hud_roi": {"contrast_p": 0.8, "blur_p": 0.25, "noise_p": 0.3},
                "ui_roi": {"contrast_p": 0.3, "noise_p": 0.2},
                "ui_aug": ui_overrides,
            }
            stats_dir = Path(trainer.save_dir) / "stats"
            stats_dir.mkdir(parents=True, exist_ok=True)
            aug_path = stats_dir / "aug_summary.yaml"
            aug_path.write_text(yaml.safe_dump(aug_summary, sort_keys=False))
            _log_mlflow(mlflow, aug_path, artifact_path="stats")
        except Exception as e:
            print(f"[mlflow] Failed aug summary: {e}")

    def _log_mlflow_artifacts_end(trainer):
        _log_run_artifacts(mlflow, trainer)

    model.add_callback("on_train_start", _log_mlflow_metadata)
    model.add_callback("on_train_end", _log_mlflow_artifacts_end)

    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        cache=args.cache,
        close_mosaic=args.close_mosaic,
        rect=args.rect,
        amp=args.amp,
        plots=True,
        exist_ok=args.exist_ok,
        resume=args.resume,
        seed=args.seed,
        **ui_overrides,
    )


if __name__ == "__main__":
    main()
