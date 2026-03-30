import os
from ultralytics import YOLO

DATA_YAML = "/home/ec2-user/model_training/yolo26_training_complete_setup/overfit.yaml"

# MLflow tracking configuration
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "new_model_training")
os.environ.setdefault("MLFLOW_RUN", "yolo26n_overfit20_singlecls")


def main() -> None:
    model = YOLO("yolo26n.pt")
    model.train(
        data=DATA_YAML,
        epochs=100,
        imgsz=640,
        batch=4,
        device=0,
        project="new_model_training",
        name="yolo26n_overfit20_singlecls",
        patience=0,
        # Force fast overfit
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.0005,
        warmup_epochs=0.0,
        # Disable augmentations
        close_mosaic=0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        # Collapse all classes into one for diagnosis
        single_cls=True,
    )


if __name__ == "__main__":
    main()
