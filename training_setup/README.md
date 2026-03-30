# Rooter YOLO11n Training Setup (PyTorch + Ultralytics)

This setup trains the same model type used by `rooter-sample-app` (`YOLO11n` exported to **TFLite**) and gives you scripts to verify data, preview augmentations, and visualize results.

## 1) Environment Setup

```bash
cd /home/ec2-user/model_training/training_setup
python3 -m venv .venv
source .venv/bin/activate

# Install CUDA-enabled PyTorch (for T4). Adjust if you prefer CPU.
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install training deps
pip install -r requirements.txt
```

## 2) Dataset YAML (Ultralytics format)

We already generated `configs/bgmi.yaml` from your existing dataset class list. If you change class names or add classes, regenerate it:

```bash
python scripts/make_dataset_yaml.py \
  --source /home/ec2-user/model_training/data_20_11_25/data.yaml \
  --dataset-root /home/ec2-user/model_training/data_20_11_25 \
  --out configs/bgmi.yaml
```

The YAML points to:
- `images/train` and `images/val`
- `labels/train` and `labels/val`

## 3) Verify Dataset Quality

```bash
python scripts/verify_dataset.py --data configs/bgmi.yaml --out-dir reports
```

Outputs:
- `reports/dataset_summary.json`
- `reports/class_distribution.png`

## 4) Visualize Samples + Augmentations

```bash
python scripts/visualize_samples.py --data configs/bgmi.yaml --split train --count 9 --out reports/train_samples.jpg
python scripts/preview_augs.py --data configs/bgmi.yaml --split train --count 4 --out reports/augs_preview.jpg
```

## 5) Train YOLO11n

```bash
python scripts/train.py \
  --data configs/bgmi.yaml \
  --model yolo11n.pt \
  --imgsz 640 \
  --epochs 100 \
  --batch 16 \
  --device 0 \
  --cache \
  --project runs/rooter \
  --name yolo11n_custom
```

Training artifacts (including loss curves and sample predictions) will appear under:
```
runs/rooter/yolo11n_custom/
```

Ultralytics automatically saves:
- `results.png`
- `labels.jpg`
- `train_batch0.jpg`
- `val_batch0_pred.jpg`

### TensorBoard (optional)

```bash
tensorboard --logdir runs/rooter --bind_all
```

## 6) Evaluate on Val

```bash
python scripts/eval.py --weights runs/rooter/yolo11n_custom/weights/best.pt --data configs/bgmi.yaml --imgsz 640
```

## 7) Export to TFLite and Copy into App

**Note:** TFLite export requires Python **3.10+** because Ultralytics uses `onnx2tf`. We set up a separate env for export:

```bash
cd /home/ec2-user/model_training/training_setup
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install "tf_keras<=2.19.0" "sng4onnx>=1.0.1" "onnx_graphsurgeon>=0.3.26" \
  "ai-edge-litert>=1.2.0" "onnx2tf>=1.26.3" "onnxslim>=0.1.67" tensorflow==2.19.0 \
  --extra-index-url https://pypi.ngc.nvidia.com
```

The app currently loads:
- `best_float16_7_oct.tflite`
- `metadata_7_oct.yaml`

Export your trained model to **TFLite float16** and copy into app assets:

```bash
python scripts/export_tflite.py \
  --weights runs/rooter/yolo11n_custom/weights/best.pt \
  --imgsz 640 \
  --half \
  --copy-assets /home/ec2-user/rooter-sample-app/app/src/main/assets \
  --model-name best_float16_7_oct.tflite \
  --metadata-name metadata_7_oct.yaml
```

This will replace the model used by the app without changing code.

## 8) Preview TFLite On Server (No Phone)

You can run the exported **TFLite** model with the **same preprocessing + postprocessing** as the app and generate preview images + timing stats:

```bash
source .venv311/bin/activate
python scripts/preview_tflite.py \
  --data configs/bgmi.yaml \
  --split val \
  --count 9 \
  --out-dir reports/tflite_preview \
  --conf 0.5 \
  --iou 0.1 \
  --threads 2
```

Outputs:
- `reports/tflite_preview/*_preview.jpg` (detections drawn)
- `reports/tflite_preview/results.json` (timings + raw detections)

Note: Speed on server CPU is **not** the same as phone GPU, but the **detection quality** will match the app pipeline.

## 9) App Side: No Code Change Needed

`YoloDetector.kt` loads `best_float16_7_oct.tflite` and `metadata_7_oct.yaml` by name. Once replaced, rebuild the APK and you’re running your new classes.

---

## Notes / Tips

- If you **change class names or count**, make sure `metadata_7_oct.yaml` matches your new class list (this is handled by Ultralytics export).
- If you want **int8 TFLite** for smaller size:
  ```bash
  python scripts/export_tflite.py --weights ... --imgsz 640 --int8 --data configs/bgmi.yaml
  ```
- If training is unstable, try reducing `batch`, or increasing `epochs`, and watch `results.png` and `val_batch*` outputs.
