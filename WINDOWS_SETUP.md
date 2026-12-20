# Windows GPU Environment Setup Guide

**Anaconda Prompt | CUDA 12.1 | PyTorch 2.x**

> **Note on Environment Versions:** This guide documents the original local Windows GPU environment (Python 3.10, CUDA 12.1) used to develop and train the project. The public GitHub repository has since been refactored into a modular `src/` layout and is continuously tested on Python 3.11 via GitHub Actions.

---

## Step 1 — Verify GPU & CUDA

Open **Anaconda Prompt** and run:

```cmd
nvidia-smi
```

This shows your GPU model, VRAM, and driver version. Note the CUDA version shown in the top-right corner — it must be **12.1 or higher** for this setup.

---

## Step 2 — Create Conda Environment

Create a dedicated Python 3.10 environment:

```cmd
conda create -n vista_j python=3.10 -y
conda activate vista_j
pip install --upgrade pip
```

---

## Step 3 — Core Deep Learning Stack

Install PyTorch 2.x with CUDA 12.1.

### 3A — PyTorch + CUDA

```cmd
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify CUDA is working:

```cmd
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0)); print('PyTorch:', torch.__version__)"
```

> **Warning:** Must print `CUDA: True` before proceeding. If `False`, your driver or CUDA version is mismatched.

### 3B — Core Library Versions

| Library | Version | Purpose |
| :--- | :--- | :--- |
| `torch` | `2.5.1+cu121` | Deep learning framework |
| `torchvision` | `0.20.1+cu121` | Image transforms |
| `torchaudio` | `2.5.1+cu121` | Audio (dependency) |
| `ultralytics` | `8.4.72` | YOLOv8 detection |
| `sahi` | `0.11.x` | Slicing Aided Hyper Inference |
| `supervision` | `0.27.0` | Tracking + visualization |
| `numpy` | `2.2.6` | Numerical computing |
| `opencv-python` | `4.12.0.88` | Image/video processing |
| `pandas` | `2.2.3` | Data manipulation |
| `matplotlib` | `3.9.x` | Plotting & visualization |
| `scikit-learn` | `1.5.x` | ML utilities |
| `scipy` | Latest stable | Scientific computing |
| `shapely` | `2.0.6` | VOI (Visibility Obstruction Index) computation |
| `pgmpy` | `0.1.26` | Causal Bayesian Network (CBN) in the Causal AI module |
| `filterpy` | `1.4.5` | Kalman filter used inside ByteTrack for trajectory estimation |
| `torch-geometric` | `2.6.1` | Framework for Spatial-Temporal Graph Transformer (STGT) |

---

## Step 4 — Tracking & Analysis Libraries

Install ByteTrack, VOI computation, and Causal AI libraries:

```cmd
pip install bytetracker
pip install lap
pip install shapely
pip install networkx
pip install pgmpy
pip install shap
pip install scikit-learn pandas numpy matplotlib opencv-python
pip install filterpy
pip install ffmpeg-python
```

### Tracking & Analysis Library Reference

| Library | Purpose | Used In |
| :--- | :--- | :--- |
| `bytetracker` | ByteTrack Multi-Object Tracking | Stage 3 — Tracking pipeline |
| `lap` | Linear Assignment Problem solver | ByteTrack internal |
| `shapely` | Geometry for VOI zone computation | VOI Index calculation |
| `networkx` | DAG for causal graph structure | Causal Bayesian Network |
| `pgmpy` | Causal Bayesian Network (PC algorithm) | Causal AI / Explainability |
| `shap` | SHAP explainability values | Feature attribution |
| `filterpy` | Kalman filter for tracking | ByteTrack / DeepSORT |
| `ffmpeg-python` | Video processing / frame extraction | Dataset preparation |
| `scikit-learn` | ML metrics, preprocessing | Evaluation / STGT |
| `pandas` | Data manipulation | Feature extraction |
| `numpy` | Numerical arrays | Throughout pipeline |
| `matplotlib` | Plotting training curves, results | Evaluation |
| `opencv-python` | Image/video I/O, frame extraction | Dataset + inference |

---

## Step 5 — Graph Neural Network (STGT)

Install PyTorch Geometric for the Spatial-Temporal Graph Transformer (STGT):

```cmd
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu121.html
```

| Library | Version | Purpose |
| :--- | :--- | :--- |
| `torch-geometric` | `2.6.1` | Graph Neural Network framework |
| `torch-scatter` | `cu121` compatible | Sparse tensor scatter ops |
| `torch-sparse` | `cu121` compatible | Sparse matrix operations |

---

## Step 6 — Additional Utilities

```cmd
pip install gdown
pip install pyyaml
pip install tqdm
pip install Pillow
pip install seaborn
pip install tensorboard
pip install jupyter notebook
```

| Library | Purpose |
| :--- | :--- |
| `gdown` | Download weights from Google Drive |
| `pyyaml` | YAML config file parsing |
| `tqdm` | Progress bars |
| `Pillow` | Image processing |
| `seaborn` | Statistical visualization |
| `tensorboard` | Training curve visualization |
| `jupyter notebook` | Interactive development |

---

## Step 7 — Verify Full Installation

Run this complete verification script in Anaconda Prompt:

```cmd
python -c "
import torch
import ultralytics
import cv2
import numpy as np
import pandas as pd
import shapely
import pgmpy
import shap
import networkx
import sklearn
print('All imports successful!')
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0))
print('PyTorch:', torch.__version__)
print('Ultralytics:', ultralytics.__version__)
"
```

> **Warning:** All imports must succeed and `CUDA available: True` must print before starting any training.

---

## Step 8 — Original Project Folder Structure

Original working directory layout (per the setup guide):

```text
vista_j/
├── data/
│   ├── frames/             # Extracted frames (JPG)
│   ├── annotations/        # YOLO-format .txt labels
│   └── datasets.yaml       # YOLOv8 dataset config
├── models/
│   ├── stage1_visdrone/    # After VisDrone pretraining
│   ├── stage2_jatayu/      # After JATAYU domain adaptation
│   └── stage3_ijd/         # Final IJD fine-tuning
├── tracking/
│   └── bytetrack_config.yaml
├── features/
│   └── voi_calculator.py
├── prediction/
│   ├── stgt_model.py
│   └── conflict_features.py
├── causal/
│   ├── causal_bn.py
│   └── nlg_templates.py
├── twin/
│   └── digital_twin.py
├── pipeline/
│   └── vista_j_main.py
└── eval/
    └── ablation.py
```

---

## Quick Reference — All Install Commands

Copy-paste this entire block into Anaconda Prompt in one go:

```cmd
conda create -n vista_j python=3.10 -y
conda activate vista_j
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics sahi supervision
pip install bytetracker lap shapely networkx pgmpy shap filterpy ffmpeg-python
pip install scikit-learn pandas numpy matplotlib opencv-python scipy
pip install torch-geometric
pip install gdown pyyaml tqdm Pillow seaborn tensorboard jupyter
```

> **Note:** Run `nvidia-smi` first to confirm CUDA 12.1+ is available before installing PyTorch.

---

## Summary — Stage-wise Library Requirements

| Pipeline Stage | Key Libraries |
| :--- | :--- |
| Stage 1 — VisDrone Pretraining | `torch`, `ultralytics`, `sahi` |
| Stage 2 — JATAYU Domain Adaptation | `torch`, `ultralytics` |
| Stage 3 — Detection + Tracking | `ultralytics`, `bytetracker`, `lap`, `filterpy`, `supervision` |
| Stage 4 — VOI Computation | `shapely`, `numpy`, `opencv-python` |
| Stage 5 — STGT Prediction | `torch`, `torch-geometric`, `networkx`, `pandas` |
| Stage 6 — Causal AI | `pgmpy`, `shap`, `networkx`, `scikit-learn` |
| Stage 7 — Digital Twin | `opencv-python`, `matplotlib`, `numpy` |
| Evaluation | `scikit-learn`, `matplotlib`, `seaborn`, `pandas` |
