# VISTA-J Trained Weights

This folder is intentionally empty in the Git repository.

The trained weight files are too large for Git and are distributed via **GitHub Releases** instead.

**Download from:** https://github.com/mishrasanskar7/VISTA-J/releases/tag/weights-v1

---

## Release Contents (`weights-v1`)

The release provides **4 zip files** that must be extracted to obtain the `.pt` weight files:

| Zip File | Extracts To | Size | Description |
| :--- | :--- | :---: | :--- |
| `stage2_jatayu_best_FINAL.zip` | `stage2_jatayu_best_FINAL.pt` | ~45.8 MB | Stage 2: JATAYU domain adaptation (YOLOv8m, SGD, lr=0.01, 30 epochs) |
| `stage3_ijd_best.zip` | `best.pt` | ~45.8 MB | **Main inference weight** — Stage 3 (IJD) best, mAP@50=0.5639 |
| `stage3_ijd_last.zip` | `last.pt` | ~45.8 MB | Stage 3 (IJD) last epoch checkpoint |
| `vista_j_final.zip` | `VISTA_J_FINAL.pt` | ~45.8 MB | **Production model** — Final Stage 3 model (alias of best) |

---

## Download & Setup

### 1. Download from GitHub Releases
Go to: https://github.com/mishrasanskar7/VISTA-J/releases/tag/weights-v1

Download all 4 `.zip` files (or run `bash scripts/download_weights.sh` from the repository root).

### 2. Extract Weights
Place the downloaded `.zip` files in this `weights/` folder, then extract:

```bash
# Navigate to weights folder
cd weights/

# Extract all weights
unzip -o stage2_jatayu_best_FINAL.zip
unzip -o stage3_ijd_best.zip
unzip -o stage3_ijd_last.zip
unzip -o vista_j_final.zip

# Verify extracted .pt files
ls -la *.pt

# Expected output:
# stage2_jatayu_best_FINAL.pt
# best.pt
# last.pt
# VISTA_J_FINAL.pt
```

---

## Usage

### Main Inference (Recommended — Production Model)
```bash
python scripts/infer_video.py \
  --input assets/vista_j_final_planning_report.mp4 \
  --output outputs/vista_j_final_planning_report_annotated.mp4 \
  --weights weights/VISTA_J_FINAL.pt \
  --config configs/sahi_inference.yaml
```

### Alternative: Explicit Stage 3 Best
```bash
python scripts/infer_video.py \
  --input assets/vista_j_final_planning_report.mp4 \
  --output outputs/vista_j_final_planning_report_best.mp4 \
  --weights weights/best.pt \
  --config configs/sahi_inference.yaml
```

### Stage 2 Only (JATAYU Domain Adaptation)
```bash
python scripts/infer_video.py \
  --input assets/vista_j_final_planning_report.mp4 \
  --output outputs/vista_j_final_planning_report_stage2.mp4 \
  --weights weights/stage2_jatayu_best_FINAL.pt \
  --config configs/sahi_inference.yaml
```

---

## Training Pipeline (3-Stage)

| Stage | Dataset | Optimizer | LR | Epochs | Key Setting |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Stage 1 | VisDrone | SGD | 0.01 | 100 | Foundation pretraining (weights not included) |
| Stage 2 | JATAYU (~30K Indian images) | SGD | 0.01 | 30 | Indian domain adaptation |
| Stage 3 | IJD (777/252/100) | AdamW | 5e-4 | 100 | `freeze=6`, `batch=4`, `--hyp configs/hyperparams_stage3_ijd.yaml` |

> **Note:** Stage 1 (VisDrone) weights are not included in this release. The pipeline starts from Stage 2 (JATAYU) weights.

---

## Performance Metrics (Stage 3 on IJD Test Set)

| Metric | Value |
| :--- | :--- |
| mAP@50 | 0.5639 |
| mAP@50-95 | 0.3741 |
| Precision | 0.8599 |
| Recall | 0.4975 |
| Inference Speed | 24.24 ms/frame (41.3 FPS on RTX 3050 8GB) |

### Per-Class AP@50 (IJD Test — 8 Official Benchmark Classes)

| Class | AP@50 |
| :--- | :---: |
| Pedestrian | 0.8427 |
| Car | 0.8216 |
| Auto-rickshaw | 0.7548 |
| E-rickshaw | 0.6257 |
| Bus | 0.6057 |
| Bicycle | 0.4950 |
| Motorcycle | 0.3660 |
| Cycle-rickshaw | 0.0000 |

> **Note:** `truck` and `tractor-trolley` are excluded from the verified 8-class benchmark reported in `validation/final_benchmarking_report.json`.

---

## File Mapping Summary

| Downloaded Zip | Extracts To | Purpose |
| :--- | :--- | :--- |
| `stage2_jatayu_best_FINAL.zip` | `stage2_jatayu_best_FINAL.pt` | Stage 2 checkpoint |
| `stage3_ijd_best.zip` | `best.pt` | Main inference weight |
| `stage3_ijd_last.zip` | `last.pt` | Stage 3 last epoch |
| `vista_j_final.zip` | `VISTA_J_FINAL.pt` | Production model (alias of best) |

> **Note:** `Stage1_VisDrone.zip` (186 bytes) is a placeholder — Stage 1 VisDrone weights are **not included** in this release.
