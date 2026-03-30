#!/usr/bin/env python3
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

try:
    import albumentations as A
except Exception:  # pragma: no cover - handled at runtime
    A = None


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _resolve_path(env_key: str, fallback: Path) -> Path:
    value = os.environ.get(env_key)
    if value:
        return Path(value).expanduser().resolve()
    return fallback.resolve()


def _names_to_id(data_yaml: Path) -> dict[str, int]:
    data = _load_yaml(data_yaml)
    names = data.get("names", {})
    if isinstance(names, dict):
        return {v: int(k) for k, v in names.items()}
    return {v: i for i, v in enumerate(names)}


def _load_groups(groups_yaml: Path) -> tuple[set[str], set[str]]:
    groups = _load_yaml(groups_yaml)
    hud = set(groups.get("hud_transparent", []))
    ui = set(groups.get("ui_opaque", []))
    return hud, ui


def _odd_kernel(size: int) -> int:
    return size if size % 2 == 1 else size + 1


class OverlayAwareAlbumentations:
    """
    Custom Albumentations pipeline tuned for BGMI UI/HUD detection.

    Applies:
      1) Global capture artifacts (compression/downscale/blur/noise/light shifts)
      2) Local ROI tweaks for HUD-transparent vs UI-opaque boxes.
    """

    def __init__(
        self,
        p: float = 0.8,
        data_yaml: str | Path | None = None,
        groups_yaml: str | Path | None = None,
    ) -> None:
        env_p = os.environ.get("ULTRA_ALBU_P")
        self.p = float(env_p) if env_p is not None else p
        self.transform = None

        base_dir = Path(__file__).resolve().parent
        data_yaml = Path(data_yaml) if data_yaml else _resolve_path(
            "ULTRA_DATA_YAML", base_dir / "configs" / "bgmi.yaml"
        )
        groups_yaml = Path(groups_yaml) if groups_yaml else _resolve_path(
            "ULTRA_CLASS_GROUPS", base_dir / "configs" / "class_groups.yaml"
        )

        name_to_id = _names_to_id(data_yaml)
        hud_names, ui_names = _load_groups(groups_yaml)
        self.hud_ids = {name_to_id[n] for n in hud_names if n in name_to_id}
        self.ui_ids = {name_to_id[n] for n in ui_names if n in name_to_id}

        if A is None:
            return

        # Global, non-spatial transforms that mimic screen-recording artifacts.
        self.transform = A.Compose(
            [
                A.OneOf(
                    [
                        A.ImageCompression(quality_range=(45, 95), p=1.0),
                        A.Downscale(scale_range=(0.6, 0.95), p=1.0),
                    ],
                    p=0.4,
                ),
                A.OneOf(
                    [
                        A.GaussianBlur(blur_limit=(3, 5), p=0.7),
                        A.MotionBlur(blur_limit=(3, 5), p=0.3),
                    ],
                    p=0.2,
                ),
                A.GaussNoise(std_range=(0.005, 0.03), p=0.2),
                A.RandomBrightnessContrast(brightness_limit=0.08, contrast_limit=0.08, p=0.25),
                A.RandomGamma(gamma_limit=(95, 105), p=0.2),
                A.Sharpen(alpha=(0.05, 0.2), lightness=(0.8, 1.2), p=0.08),
            ]
        )

    def _apply_hud_roi(self, roi: np.ndarray) -> np.ndarray:
        # Stronger local contrast/opacity simulation + slight blur/noise
        out = roi
        if random.random() < 0.8:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-10, 10)
            out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
        if random.random() < 0.25:
            k = _odd_kernel(random.choice([3, 5]))
            out = cv2.GaussianBlur(out, (k, k), 0)
        if random.random() < 0.3:
            sigma = random.uniform(1.5, 4.0)
            noise = np.random.normal(0, sigma, out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return out

    def _apply_ui_roi(self, roi: np.ndarray) -> np.ndarray:
        # Keep edges crisp; only mild intensity/noise changes
        out = roi
        if random.random() < 0.3:
            alpha = random.uniform(0.9, 1.1)
            beta = random.uniform(-8, 8)
            out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
        if random.random() < 0.2:
            sigma = random.uniform(1.0, 3.0)
            noise = np.random.normal(0, sigma, out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return out

    def _apply_local_overlays(
        self,
        img: np.ndarray,
        bboxes: np.ndarray,
        cls_ids: np.ndarray,
        normalized: bool,
    ) -> np.ndarray:
        h, w = img.shape[:2]
        if bboxes is None or len(bboxes) == 0:
            return img
        cls_ids = np.array(cls_ids).reshape(-1)
        for (x, y, bw, bh), cls_id in zip(bboxes, cls_ids):
            cls_id = int(cls_id)
            if normalized:
                x *= w
                y *= h
                bw *= w
                bh *= h
            x1 = int(max(0, x - bw / 2))
            y1 = int(max(0, y - bh / 2))
            x2 = int(min(w - 1, x + bw / 2))
            y2 = int(min(h - 1, y + bh / 2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            roi = img[y1:y2, x1:x2]
            if cls_id in self.hud_ids:
                roi = self._apply_hud_roi(roi)
            elif cls_id in self.ui_ids:
                roi = self._apply_ui_roi(roi)
            img[y1:y2, x1:x2] = roi

        return img

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        if A is None or self.transform is None or random.random() > self.p:
            return labels

        img = labels.get("img")
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            return labels

        # Global transform (non-spatial)
        img = self.transform(image=img)["image"]

        # Local overlay adjustments by class group
        instances = labels.get("instances")
        cls = labels.get("cls")
        if instances is None or cls is None or len(cls) == 0:
            labels["img"] = img
            return labels

        instances.convert_bbox("xywh")
        bboxes = instances.bboxes
        img = self._apply_local_overlays(img, bboxes, cls, instances.normalized)
        labels["img"] = img
        return labels


def patch_ultralytics_albumentations() -> None:
    """Monkey-patch Ultralytics Albumentations to use our custom pipeline."""
    import ultralytics.data.augment as augment

    augment.Albumentations = OverlayAwareAlbumentations
