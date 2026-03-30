#!/usr/bin/env python3
import argparse
import csv
import os
import tempfile
import time
from pathlib import Path

import yaml


def _load_yaml(path: Path):
    return yaml.safe_load(path.read_text())


def _find_experiment_id(store: Path, name: str):
    for exp_dir in store.iterdir():
        if not exp_dir.is_dir():
            continue
        meta = exp_dir / "meta.yaml"
        if not meta.exists():
            continue
        data = _load_yaml(meta)
        if data.get("name") == name:
            return exp_dir.name
    return None


def _load_metric_file(path: Path):
    series = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        # format: timestamp value step
        try:
            step = int(float(parts[2]))
            val = float(parts[1])
        except Exception:
            continue
        series.append((step, val))
    series.sort(key=lambda x: x[0])
    return series


def _best_last(series):
    if not series:
        return None, None, 0
    last = series[-1][1]
    best = max(v for _, v in series)
    steps = series[-1][0] + 1
    return best, last, steps


def _fmt_time(ms):
    if not ms:
        return None
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ms / 1000))


def _plot_lines(series_map, title, out_path: Path, ylabel: str):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[fuse] matplotlib not available: {e}")
        return False
    if not series_map:
        return False
    plt.figure(figsize=(10, 6))
    for label, series in series_map.items():
        if not series:
            continue
        xs = [s for s, _ in series]
        ys = [v for _, v in series]
        plt.plot(xs, ys, label=label)
    plt.title(title)
    plt.xlabel("epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return True


def main():
    ap = argparse.ArgumentParser(description="Fuse multiple MLflow runs into a summary experiment")
    ap.add_argument("--store", default="/home/ec2-user/model_training/training_setup/runs/mlflow")
    ap.add_argument("--source-experiment", required=True, help="Source MLflow experiment name")
    ap.add_argument("--run-name", required=True, help="Run name filter (exact match)")
    ap.add_argument(
        "--target-experiment",
        default=None,
        help="Target experiment name (default: <source>_fused_<run-name>)",
    )
    ap.add_argument("--tag", default=None, help="Optional tag for the fused run")
    args = ap.parse_args()

    store = Path(args.store).expanduser().resolve()
    if not store.exists():
        raise SystemExit(f"Store not found: {store}")

    src_exp_id = _find_experiment_id(store, args.source_experiment)
    if not src_exp_id:
        raise SystemExit(f"Source experiment not found: {args.source_experiment}")

    src_exp_dir = store / src_exp_id
    runs = []
    for run_meta in src_exp_dir.glob("*/meta.yaml"):
        if run_meta.parent.name == "meta.yaml":
            continue
        data = _load_yaml(run_meta)
        if data.get("run_name") != args.run_name:
            continue
        runs.append((run_meta.parent.name, data))

    if not runs:
        raise SystemExit(f"No runs found for run_name={args.run_name}")

    # Build summaries and time series
    summary_rows = []
    mAP50_series = {}
    mAP5095_series = {}
    precision_series = {}
    recall_series = {}
    train_box_series = {}
    train_cls_series = {}
    train_dfl_series = {}

    for run_id, meta in runs:
        metrics_dir = src_exp_dir / run_id / "metrics"
        metrics_metrics = metrics_dir / "metrics"
        metrics_train = metrics_dir / "train"

        mAP50 = _load_metric_file(metrics_metrics / "mAP50B") if (metrics_metrics / "mAP50B").exists() else []
        mAP5095 = _load_metric_file(metrics_metrics / "mAP50-95B") if (metrics_metrics / "mAP50-95B").exists() else []
        precision = _load_metric_file(metrics_metrics / "precisionB") if (metrics_metrics / "precisionB").exists() else []
        recall = _load_metric_file(metrics_metrics / "recallB") if (metrics_metrics / "recallB").exists() else []

        train_box = _load_metric_file(metrics_train / "box_loss") if (metrics_train / "box_loss").exists() else []
        train_cls = _load_metric_file(metrics_train / "cls_loss") if (metrics_train / "cls_loss").exists() else []
        train_dfl = _load_metric_file(metrics_train / "dfl_loss") if (metrics_train / "dfl_loss").exists() else []

        best_mAP50, last_mAP50, steps = _best_last(mAP50)
        best_mAP5095, last_mAP5095, _ = _best_last(mAP5095)
        best_precision, last_precision, _ = _best_last(precision)
        best_recall, last_recall, _ = _best_last(recall)

        st = meta.get("start_time")
        et = meta.get("end_time")
        duration = (et - st) / 1000.0 if st and et else None

        summary_rows.append({
            "run_id": run_id,
            "run_name": meta.get("run_name"),
            "status": meta.get("status"),
            "start_time": _fmt_time(st),
            "end_time": _fmt_time(et),
            "duration_s": duration,
            "epochs": steps,
            "best_mAP50B": best_mAP50,
            "last_mAP50B": last_mAP50,
            "best_mAP50-95B": best_mAP5095,
            "last_mAP50-95B": last_mAP5095,
            "best_precisionB": best_precision,
            "last_precisionB": last_precision,
            "best_recallB": best_recall,
            "last_recallB": last_recall,
        })

        label = run_id[:8]
        mAP50_series[label] = mAP50
        mAP5095_series[label] = mAP5095
        precision_series[label] = precision
        recall_series[label] = recall
        train_box_series[label] = train_box
        train_cls_series[label] = train_cls
        train_dfl_series[label] = train_dfl

    # Prepare output dir
    out_dir = Path(tempfile.mkdtemp(prefix="mlflow_fusion_"))

    # Write summary CSV
    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plots
    _plot_lines(mAP50_series, "mAP50B across runs", out_dir / "mAP50B_all_runs.png", "mAP50B")
    _plot_lines(mAP5095_series, "mAP50-95B across runs", out_dir / "mAP50-95B_all_runs.png", "mAP50-95B")
    _plot_lines(train_box_series, "Train box_loss across runs", out_dir / "train_box_loss_all_runs.png", "box_loss")
    _plot_lines(train_cls_series, "Train cls_loss across runs", out_dir / "train_cls_loss_all_runs.png", "cls_loss")
    _plot_lines(train_dfl_series, "Train dfl_loss across runs", out_dir / "train_dfl_loss_all_runs.png", "dfl_loss")

    # Log to MLflow (file store)
    import mlflow

    mlflow.set_tracking_uri(f"file://{store}")
    target_name = args.target_experiment or f"{args.source_experiment}_fused_{args.run_name}"
    exp = mlflow.get_experiment_by_name(target_name)
    if exp is None:
        exp_id = mlflow.create_experiment(target_name)
    else:
        exp_id = exp.experiment_id

    with mlflow.start_run(experiment_id=exp_id, run_name=f"fused_{args.run_name}") as run:
        mlflow.log_param("source_experiment", args.source_experiment)
        mlflow.log_param("source_experiment_id", src_exp_id)
        mlflow.log_param("run_name", args.run_name)
        mlflow.log_param("run_count", len(summary_rows))
        if args.tag:
            mlflow.set_tag("note", args.tag)
        # Aggregate metrics
        best_mAP50s = [r["best_mAP50B"] for r in summary_rows if r["best_mAP50B"] is not None]
        if best_mAP50s:
            mlflow.log_metric("best_mAP50B_max", max(best_mAP50s))
            mlflow.log_metric("best_mAP50B_mean", sum(best_mAP50s) / len(best_mAP50s))
        best_mAP5095s = [r["best_mAP50-95B"] for r in summary_rows if r["best_mAP50-95B"] is not None]
        if best_mAP5095s:
            mlflow.log_metric("best_mAP50-95B_max", max(best_mAP5095s))
            mlflow.log_metric("best_mAP50-95B_mean", sum(best_mAP5095s) / len(best_mAP5095s))

        # Log artifacts
        for p in out_dir.iterdir():
            mlflow.log_artifact(str(p), artifact_path="fusion")

    print(f"Fused experiment created: {target_name}")
    print(f"Artifacts logged from: {out_dir}")


if __name__ == "__main__":
    main()
