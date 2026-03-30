import os
from ultralytics import YOLO

DATA_YAML = "/home/ec2-user/model_training/data/data_20_11_25/data.yaml"

# MLflow tracking configuration (local server at http://localhost:5000)
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "new_model_training")
os.environ.setdefault("MLFLOW_RUN", "yolo26n_data_20_11_25")


def main() -> None:
    model = YOLO("yolo26n.pt")
    model.train(
        data=DATA_YAML,
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        project="new_model_training",
        name="yolo26n_data_20_11_25",
    )


if __name__ == "__main__":
    main()
