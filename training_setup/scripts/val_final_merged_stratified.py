#!/usr/bin/env python3
import argparse
import os
import re
from pathlib import Path

import yaml
from ultralytics import YOLO


def _load_names_list(data_yaml: Path):
    data = yaml.safe_load(data_yaml.read_text())
    names = data.get("names", [])
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)


def _ensure_data_yaml(dataset_root: Path) -> Path:
    out_path = dataset_root / "data_ultra.yaml"
    if out_path.exists():
        return out_path

    src_yaml = dataset_root / "data.yaml"
    if not src_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml at {src_yaml}")

    names = _load_names_list(src_yaml)
    if not names:
        raise ValueError(f"No class names found in {src_yaml}")

    payload = {
        "path": str(dataset_root),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": names,
    }
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return out_path


def _sanitize_metric_name(name: str) -> str:
    name = name.replace("(", "").replace(")", "")
    return re.sub(r"[^0-9A-Za-z_\\-\\./ :]+", "", name)


def _log_mlflow_metrics(mlflow, metrics, step: int = 0):
    if not mlflow or mlflow.active_run() is None:
        return
    if not metrics:
        return
    clean = {}
    for k, v in metrics.items():
        nk = _sanitize_metric_name(str(k))
        if not nk:
            continue
        if nk not in clean:
            try:
                clean[nk] = float(v)
            except Exception:
                pass
    if clean:
        mlflow.log_metrics(clean, step=step)


def _log_artifacts_from_dir(mlflow, save_dir: Path):
    if not mlflow or mlflow.active_run() is None:
        return
    if not save_dir.exists():
        return
    for p in sorted(save_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".csv", ".txt", ".yaml"}:
            mlflow.log_artifact(str(p), artifact_path="val_artifacts")


def main():
    ap = argparse.ArgumentParser(description="Validation-only run for final_merged_stratified")
    ap.add_argument(
        "--data-root",
        default="/home/ec2-user/data_cleaning_website/Final_merged_stratified_split_yolo_format_dataset",
        help="Dataset root",
    )
    ap.add_argument("--experiment-name", default="final_merged_stratified_yolo11n", help="MLflow experiment name")
    ap.add_argument("--run-name", default="final_merged_stratified_v1", help="Training run name to validate")
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5000", help="MLflow tracking URI")
    ap.add_argument("--project", default="runs/final_merged_stratified_val", help="Ultralytics val project dir")
    ap.add_argument("--weights", default="best", help="best|last|/path/to/weights.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    dataset_root = Path(args.data_root).expanduser().resolve()
    data_yaml = _ensure_data_yaml(dataset_root)

    # Resolve weights
    root_dir = Path(__file__).resolve().parents[1]
    run_dir = root_dir / "runs" / "final_merged_stratified" / args.run_name
    if args.weights in {"best", "last"}:
        weights_path = run_dir / "weights" / f"{args.weights}.pt"
    else:
        weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"weights not found: {weights_path}")

    # MLflow setup (optional)
    os.environ["MLFLOW_TRACKING_URI"] = args.tracking_uri
    os.environ["MLFLOW_EXPERIMENT_NAME"] = args.experiment_name
    os.environ.setdefault("MLFLOW_DISABLE_TRACING", "1")

    try:
        import mlflow  # type: ignore
    except Exception:
        mlflow = None

    if mlflow:
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment(args.experiment_name)

    model = YOLO(str(weights_path))

    def _run_val():
        return model.val(
            data=str(data_yaml),
            imgsz=args.imgsz,
            device=args.device,
            project=args.project,
            name=f"{args.run_name}_val",
            plots=True,
        )

    if mlflow:
        with mlflow.start_run(run_name=f"{args.run_name}_val"):
            mlflow.log_params(
                {
                    "val_weights": str(weights_path),
                    "val_data": str(data_yaml),
                    "val_imgsz": args.imgsz,
                    "val_device": args.device,
                }
            )
            metrics = _run_val()
            metrics_dict = getattr(metrics, "results_dict", None)
            if isinstance(metrics_dict, dict):
                _log_mlflow_metrics(mlflow, metrics_dict, step=0)

            save_dir = None
            validator = getattr(model, "validator", None)
            if validator is not None and hasattr(validator, "save_dir"):
                save_dir = Path(validator.save_dir)
            if save_dir:
                _log_artifacts_from_dir(mlflow, save_dir)
    else:
        _run_val()


if __name__ == "__main__":
    main()
