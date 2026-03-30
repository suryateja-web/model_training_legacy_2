from __future__ import annotations

from pathlib import Path
from ultralytics import YOLO

WEIGHTS = "/home/ec2-user/model_training/yolo26_training_complete_setup/runs/detect/new_model_training/yolo26n_overfit5_singlecls/weights/best.pt"
LIST_FILE = Path("/home/ec2-user/model_training/yolo26_training_complete_setup/overfit5/train.txt")
OUT_DIR = Path("/home/ec2-user/model_training/yolo26_training_complete_setup/overfit5_pred_vis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    model = YOLO(WEIGHTS)
    sources = [l.strip() for l in LIST_FILE.read_text().splitlines() if l.strip()]
    model.predict(
        source=sources,
        conf=0.02,
        iou=0.7,
        imgsz=640,
        max_det=5,
        save=True,
        save_txt=False,
        project=str(OUT_DIR),
        name="",
        exist_ok=True,
    )
    print(f"Saved predictions to: {OUT_DIR}")
