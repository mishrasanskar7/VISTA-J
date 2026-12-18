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
| `stage3_ijd_best.zip` | `vista_j_stage3_ijd_best.pt` | ~45.8 MB | **Main inference weight** — Stage 3 (IJD) best, mAP@50=0.475 |
| `stage3_ijd_last.zip` | `vista_j_stage3_ijd_last.pt` | ~45.8 MB | Stage 3 (IJD) last epoch checkpoint |
| `vista_j_final.zip` | `vista_j_final.pt` | ~45.8 MB | **Production model** — Final Stage 3 model (alias of best) |

---

## Download & Setup

### 1. Download from GitHub Releases
Go to: https://github.com/mishrasanskar7/VISTA-J/releases/tag/weights-v1

Download all 4 `.zip` files.

### 2. Extract Weights
Place the downloaded `.zip` files in this `weights/` folder, then extract:

```bash
# Navigate to weights folder
cd weights/

# Extract all weights
unzip stage2_jatayu_best_FINAL.zip
unzip stage3_ijd_best.zip
unzip stage3_ijd_last.zip
unzip vista_j_final.zip

# Verify extracted .pt files
ls -la *.pt

# Expected output:
# stage2_jatayu_best_FINAL.pt
# best.pt
# last.pt
# VISTA__FINAL.pt
```

---

## Usage

### Main Inference (Recommended — Production Model)
```bash
python scripts/infer_video.py \
  --weights weights/VISTA_J_FINAL.pt \
```

### Alternative: Explicit Stage 3 Best
```bash
python scripts/infer_video.py \
  --weights weights/best.pt \
```

### Stage 2 Only (JATAYU Domain Adaptation)
```bash
python scripts/infer_video.py \
  --weights weights/stage2_jatayu_best_FINAL.pt \
```

---

## Training Pipeline (3-Stage)

| Stage | Dataset | Optimizer | LR | Epochs | Key Setting |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Stage 1 | VisDrone | SGD | 0.01 | 100 | Foundation pretraining (weights not included) |
| Stage 2 | JATAYU (~30K Indian images) | SGD | 0.01 | 30 | Indian domain adaptation |
| Stage 3 | IJD (777/252/100) | AdamW | 5e-4 | 100 | `freeze=6`, `batch=4` |

> **Note:** Stage 1 (VisDrone) weights are not included in this release. The pipeline starts from Stage 2 (JATAYU) weights.

---

## Performance Metrics (Stage 3 on IJD Test Set)

| Metric | Value |
| :--- | :--- |
| mAP@50 | 0.475 |
| mAP@50-95 | 0.330 |
| Precision | 0.758 |
| Recall | 0.496 |
| Inference Speed | 22.1 ms/frame (~45 FPS on RTX 3050 8GB) |

### Per-Class AP@50 (IJD Test)

| Class | AP@50 |
| :--- | :--- |
| Pedestrian | 0.763 |
| Car | 0.706 |
| Auto-rickshaw | 0.621 |
| Tractor-trolley | 0.583 |
| Truck | 0.541 |
| Bus | 0.487 |
| E-rickshaw | 0.426 |
| Motorcycle | 0.304 |
| Bicycle | 0.287 |
| Cycle-rickshaw | 0.000 (1 test instance) |

---

## File Mapping Summary

| Downloaded Zip | Extracts To | Purpose |
| :--- | :--- | :--- |
| `stage2_jatayu_best_FINAL.zip` | `stage2_jatayu_best_FINAL.pt` | Stage 2 checkpoint |
| `stage3_ijd_best.zip` | `best.pt` | Main inference weight |
| `stage3_ijd_last.zip` | `last.pt` | Stage 3 last epoch |
| `vista_j_final.zip` | `VISTA_J_FINAL.pt` | Production model (alias of best) |

> **Note:** `Stage1_VisDrone.zip` (186 bytes) is a placeholder — Stage 1 VisDrone weights are **not included** in this release.
