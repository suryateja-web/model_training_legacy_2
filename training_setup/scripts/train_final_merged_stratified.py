#!/usr/bin/env python3
import argparse
import os
import sys
import runpy
from pathlib import Path

import yaml


def _load_names_list(data_yaml: Path):
    data = yaml.safe_load(data_yaml.read_text())
    names = data.get("names", [])
    if isinstance(names, dict):
        # sort by numeric key
        return [names[i] for i in sorted(names)]
    return list(names)


def _ensure_data_yaml(dataset_root: Path, force: bool = False) -> Path:
    out_path = dataset_root / "data_ultra.yaml"
    if out_path.exists() and not force:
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


def _count_images(dir_path: Path) -> int:
    if not dir_path.exists():
        return 0
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sum(1 for p in dir_path.rglob("*") if p.suffix.lower() in exts)


def _log_pretrain_artifacts(mlflow, run_dir: Path, data_yaml: Path, dataset_root: Path, sample_count: int,
                            class_groups: Path, class_group: str, line_width: int):
    pre_dir = run_dir / "pretrain"
    pre_dir.mkdir(parents=True, exist_ok=True)

    viz_script = Path(__file__).resolve().parent / "visualize_samples.py"
    train_out = pre_dir / "train_samples.jpg"
    val_out = pre_dir / "val_samples.jpg"

    for split, out_path in [("train", train_out), ("val", val_out)]:
        cmd = [
            sys.executable,
            str(viz_script),
            "--data",
            str(data_yaml),
            "--split",
            split,
            "--count",
            str(sample_count),
            "--out",
            str(out_path),
            "--class-groups",
            str(class_groups),
            "--class-group",
            class_group,
            "--line-width",
            str(line_width),
        ]
        os.system(" ".join(cmd))

    for p in [train_out, val_out, data_yaml]:
        if p.exists():
            mlflow.log_artifact(str(p), artifact_path="pretrain")

    # Optional dataset reports if present
    for extra in ["class_freq_updated.csv", "class_val_ratio_report.csv"]:
        ep = dataset_root / extra
        if ep.exists():
            mlflow.log_artifact(str(ep), artifact_path="pretrain")

    # Basic counts as params
    train_count = _count_images(dataset_root / "images" / "train")
    val_count = _count_images(dataset_root / "images" / "val")
    mlflow.log_params(
        {
            "pretrain_train_images": train_count,
            "pretrain_val_images": val_count,
        }
    )


def main():
    ap = argparse.ArgumentParser(description="Train YOLO11n on Final merged stratified dataset with MLflow")
    ap.add_argument(
        "--data-root",
        default="/home/ec2-user/data_cleaning_website/Final_merged_stratified_split_yolo_format_dataset",
        help="Dataset root folder",
    )
    ap.add_argument("--experiment-name", default="final_merged_stratified_yolo11n", help="MLflow experiment name")
    ap.add_argument("--run-name", default="final_merged_stratified_v1", help="Run name")
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5000", help="MLflow tracking URI")
    ap.add_argument("--project", default="runs/final_merged_stratified", help="Ultralytics project dir")
    ap.add_argument("--model", default="yolo11n.pt", help="Base model (pretrained)")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", choices=["auto", "true", "false"], default="auto")
    ap.add_argument("--log-visuals-every", type=int, default=5)
    ap.add_argument("--visuals-per-class-count", type=int, default=1)
    ap.add_argument("--visuals-pred-conf", type=float, default=0.25)
    ap.add_argument("--pretrain-sample-count", type=int, default=12)
    ap.add_argument("--class-groups", default="configs/class_groups.yaml")
    ap.add_argument("--class-group", default="all", choices=["all", "hud", "ui", "other"])
    ap.add_argument("--line-width", type=int, default=2)
    ap.add_argument("--ui-aug", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    dataset_root = Path(args.data_root).expanduser().resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    data_yaml = _ensure_data_yaml(dataset_root)

    # Resolve class-groups path relative to training_setup
    root_dir = Path(__file__).resolve().parents[1]
    class_groups = Path(args.class_groups)
    if not class_groups.is_absolute():
        class_groups = root_dir / class_groups

    # MLflow environment (used by Ultralytics callback)
    os.environ["MLFLOW_TRACKING_URI"] = args.tracking_uri
    os.environ["MLFLOW_EXPERIMENT_NAME"] = args.experiment_name
    os.environ["MLFLOW_RUN"] = args.run_name
    os.environ.setdefault("MLFLOW_DISABLE_TRACING", "1")

    # Prepare run dir and resume behavior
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

    # Pretrain artifacts logged in the same MLflow run
    import mlflow  # type: ignore

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run(run_name=args.run_name):
        _log_pretrain_artifacts(
            mlflow,
            run_dir=run_dir,
            data_yaml=data_yaml,
            dataset_root=dataset_root,
            sample_count=args.pretrain_sample_count,
            class_groups=class_groups,
            class_group=args.class_group,
            line_width=args.line_width,
        )

        # Build argv for train.py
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
        ]
        if args.ui_aug:
            argv.append("--ui-aug")
        if resume_flag:
            argv.append("--resume")

        sys.argv = argv
        runpy.run_path(str(train_py), run_name="__main__")


if __name__ == "__main__":
    main()
