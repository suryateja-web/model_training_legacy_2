# YOLO26n setup (Ultralytics)

This folder is isolated via a local venv (`.venv`) to avoid clashing with other Ultralytics installs.

**Quick start**
1. Verify GPU:
   - `.venv/bin/python verify_gpu.py`
2. Train (edit hyperparameters in `train.py` as needed):
   - `.venv/bin/python train.py`

**Full dataset (YOLO11n)**
- Run:
  - `.venv/bin/python train_yolo11n_full.py`

**Overfit sanity check (20 images)**
- Dataset list files: `/home/ec2-user/model_training/yolo26_training_complete_setup/overfit/train.txt` and `.../val.txt`
- YAML: `/home/ec2-user/model_training/yolo26_training_complete_setup/overfit.yaml`
- Run:
  - `.venv/bin/python train_overfit.py`

**Overfit (single-class diagnostic, 20 images)**
- Collapses all classes into one to verify box learning.
- Run:
  - `.venv/bin/python train_overfit_singlecls.py`

**Overfit (single-class diagnostic, 5 images)**
- Dataset list files: `/home/ec2-user/model_training/yolo26_training_complete_setup/overfit5/train.txt` and `.../val.txt`
- YAML: `/home/ec2-user/model_training/yolo26_training_complete_setup/overfit5.yaml`
- Run:
  - `.venv/bin/python train_overfit5_singlecls.py`

**Overfit (5-class diagnostic for YOLO11n)**
- Uses top-5 most frequent classes, remapped to 0..4.
- Dataset: `/home/ec2-user/model_training/yolo26_training_complete_setup/overfit5cls.yaml`
- Build script: `/home/ec2-user/model_training/yolo26_training_complete_setup/build_overfit5cls.py`
- Run:
  - `.venv/bin/python train_overfit5cls_yolo11n.py`

**MLflow**
- Tracking URI: `http://localhost:5000`
- Experiment: `new_model_training`
- Run name: `yolo26n_data_20_11_25`

**Dataset**
- `data_ultra.yaml`: `/home/ec2-user/model_training/data/data_20_11_25/data_ultra.yaml`

**Reinstall packages**
- `.venv/bin/python -m pip install -r requirements-torch-cu124.txt`
- `.venv/bin/python -m pip install -r requirements.txt`
