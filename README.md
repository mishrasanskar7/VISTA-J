# VISTA-J: Vision-based Intelligent Safety & Traffic Analysis at Indian Junctions

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch)](https://pytorch.org)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-green?logo=ultralytics)](https://github.com/ultralytics/ultralytics)
[![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-orange)](https://github.com/ifzhang/ByteTrack)
[![pgmpy](https://img.shields.io/badge/Causal-pgmpy-purple)](https://github.com/pgmpy/pgmpy)
[![SAHI](https://img.shields.io/badge/SAHI-Sliced%20Inference-teal)](https://github.com/obss/sahi)
[![License: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey.svg)](data/README.md)
[![Paper](https://img.shields.io/badge/Paper-Ready%20for%20Submission-blueviolet)](docs/conference_submission.md)

> **Computer Vision Research Project | MANIT Bhopal Summer Internship 2026**
<<<<<<< Updated upstream

=======
>
>>>>>>> Stashed changes
> **End-to-end drone-view traffic safety system for Indian uncontrolled junctions:** Detection → Tracking → Visibility Obstruction Index (VOI) → vTTC Conflict Analysis → Causal Bayesian XAI → Adaptive Digital Twin → Command Center Dashboard.

---

## 🎯 Key Results at a Glance

| Metric | Value | Context |
| :--- | :--- | :--- |
| **Detection mAP@50 (IJD test)** | **0.475** | +16.4% over VisDrone SOTA (0.408) |
| **VOI–Accident Correlation** | **r = 0.97 (p < 0.001)** | 10 Indian junctions, MoRTH data |
| **Causal Risk P(Danger\|V=1,D=1,P=1)** | **0.99** | Expert-calibrated CPT |
| **End-to-end Latency** | **22.1 ms/frame (~45 FPS)** | RTX 3050 8GB, consumer drone MP4 input |
| **Dataset (IJD)** | **1,129 frames, 38,396 boxes, 12 classes** | First public aerial dataset for Indian junctions |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Drone MP4] --> B[YOLOv8 + SAHI\nDetection]
    B --> C[ByteTrack\nTracking]
    C --> D[Homography\nPixel→Meter]
    D --> E[VOI Calculator\nGeometric Cone + Occlusion]
    D --> F[vTTC + SSMs\nConflict Metrics]
    E --> G[Causal Bayesian\nNetwork XAI]
    F --> G
    G --> H[Counterfactual\nPlanner]
    H --> I[Adaptive Digital Twin\nMonte Carlo BEV]
    I --> J[Command Center\nDashboard]
    style A fill:#e1f5fe
    style J fill:#c8e6c9
```

---

## 🚀 Quickstart

### Prerequisites
* Python 3.10+
* CUDA 11.8+ (for GPU) or CPU-only
* 4 GB RAM minimum

### Install
```bash
git clone [https://github.com/mishrasankar7/VISTA-J.git](https://github.com/mishrasankar7/VISTA-J.git)
cd VISTA-J
pip install -r requirements.txt
# For experimental STGT:
pip install torch-geometric==2.6.1
```
## ⚠️ Windows Users

> **Make is a Unix tool** — it doesn't work in Windows `cmd.exe` or PowerShell by default.

**Use Git Bash instead** (installed with [Git for Windows](https://git-scm.com/download/win)):

```bash
# Open Git Bash, then:
cd path/to/VISTA-J
make help
make infer INPUT_VIDEO=assets/demo_1.mp4

Or use VS Code → Terminal → Select Git Bash as default shell.

Alternative: WSL2 (wsl --install) or mingw32-make (via choco install mingw).

### Download Weights (from Releases)
```bash
bash scripts/download_weights.sh
# Places 4 .pt files in weights/
```

### Run Demo on Your Video
```bash
# Option 1: Single video inference (full pipeline)
python scripts/infer_video.py \
  --input assets/demo_1.mp4 \
  --output outputs/demo_1_annotated.mp4 \
  --weights weights/VISTA-J_Final_Weights.pt \
  --config configs/sahi_inference.yaml

# Option 2: SAHI sliced inference for 4K input
python scripts/infer_sahi.py \
  --input assets/demo_1.mp4 \
  --output outputs/demo_1_sahi.mp4
```

### Train Stage 3 (IJD Fine-tuning)
```bash
python scripts/train_stage3.py \
  --data configs/data_ijd.yaml \
  --cfg configs/hyperparams_stage3_ijd.yaml \
  --weights weights/stage2_jatayu_best_FINAL.pt \
  --epochs 100 --batch 4 --device 0
```

### Train Causal Bayesian Network
```bash
python scripts/train_causal_bn.py \
  --data validation/VISTA_J_FINAL_THESIS_SUMMARY.csv \
  --config configs/causal_bn_cpt.yaml
```

---

## 📊 Results (From Paper)

### Per-Class AP@50 (IJD Test, 100 images, 3,039 instances)

| Class | AP@50 | Train Instances | Test Instances |
| :--- | :---: | :---: | :---: |
| Pedestrian | 0.763 | 1,247 | 892 |
| Car | 0.706 | 8,921 | 1,892 |
| Auto-rickshaw | 0.621 | 4,532 | 987 |
| Truck | 0.541 | 1,234 | 289 |
| Bus | 0.487 | 892 | 234 |
| E-rickshaw | 0.426 | 11 | 378 |
| Tractor-trolley | 0.583 | 1,021 | 212 |
| Motorcycle | 0.304 | 2,189 | 456 |
| Bicycle | 0.287 | 567 | 102 |
| Cycle-rickshaw | 0.000 | 3 | 1 |
| Tree occlusion zone | — | 421 | 0 |
| Structure occlusion zone | — | 189 | 0 |
| **Overall mAP@50** | **0.475** | — | — |
| **mAP@50-95** | **0.330** | — | — |
| **Precision / Recall** | **0.758 / 0.496** | — | — |

> **Note:** Occlusion zone classes have 0 test instances due to spatial stratification. E-rickshaw (11 train) and cycle-rickshaw (1 test) are underrepresented — see [Limitations & Future Work](#-limitations--future-work).

### SOTA Comparison (VisDrone Benchmark)

| Method | Backbone | mAP@50 | Params | FPS (T4) |
| :--- | :--- | :---: | :---: | :---: |
| YOLOv5s | CSPDarknet | 0.382 | 7.2M | 85 |
| YOLOv8n | CSPDarknet | 0.391 | 3.2M | 120 |
| VisDrone SOTA (2023) | — | 0.408 | — | — |
| **VISTA-J (Ours)** | **YOLOv8m + 3-Stage TL + SAHI** | **0.475** | **25.8M** | **47 (RTX 3050)** |

### Ablation Study (Stage 3 Configuration)

| Configuration | mAP@50 | Δ vs Best |
| :--- | :---: | :---: |
| Stage 3 only (scratch, 777 frames) | 0.213 | -26.2 pp |
| Stage 1 → Stage 3 (skip JATAYU) | 0.341 | -13.4 pp |
| Stage 1 → 2 → 3 (no freeze) | 0.438 | -3.7 pp |
| **Stage 1 → 2 → 3 (freeze=6, AdamW, lr=5e-4)** | **0.475** | **Best** |
| + SAHI inference | 0.475+ | +small obj recall |

---

## 🧠 Novel Contributions

| # | Component | Innovation |
| :---: | :--- | :--- |
| **S1** | **Indian Junction Dataset (IJD)** | First public aerial drone dataset for Indian uncontrolled junctions: 1,129 frames, 38,396 annotations, 12 classes (8 vehicle/pedestrian + `auto_rickshaw`, `e_rickshaw`, `cycle_rickshaw`, `tractor_trolley` + 2 occlusion zones) from 24 real junction videos |
| **S2** | **3-Stage Progressive Transfer Learning + SAHI** | VisDrone (aerial foundation) → JATAYU (Indian domain) → IJD (task-specific); `freeze=6` preserves Indian features; SAHI slicing for small objects |
| **S3** | **Visibility Obstruction Index (VOI)** | Geometric viewshed occlusion metric: 60° cone, 20m depth, $\alpha = 0.30$; $\text{VOI} = (\text{cone\_area} \cap \text{occlusion}) / \text{cone\_area}$; $r = 0.97$ with MoRTH accident data ($n = 10, p < 0.001$) |
| **S4** | **vTTC Conflict Metric** | VOI-weighted Time-to-Collision: $\text{vTTC} = \text{TTC} \times (1 - \text{VOI})$; calibrated thresholds for Indian mixed traffic ($\text{TTC} \le 1.25\text{s}$, $\text{PET} \le -1.25\text{s}$, $\text{DPET} \le 0.7\text{s}$); spatial interaction graph |
| **S5** | **Causal Bayesian Network + Counterfactual Planner** | 4-node CBN (`Visibility`, `Density`, `Proximity` → `Risk`); $P(\text{Danger} \mid V=1, D=1, P=1) = 0.99$; counterfactual intervention simulation for risk reduction |
| **S6** | **Adaptive Digital Twin** | Monte Carlo BEV simulation from detected trajectories only (no road network model); what-if scenario analysis integrated in dashboard |

---

## 📁 Repository Structure

```text
VISTA-J/
├── assets/                 # Demo videos, architecture diagram
├── configs/                # All YAML configs (data, hyperparams, SAHI, VOI, CBN, Digital Twin)
├── data/                   # Dataset access (download script, splits, class names)
├── docs/                   # Proposal, literature review, resume bullets, one-pager, pitch scripts
├── notebooks/              # 7 cleaned notebooks (stages 1-3, pipeline, VOI, CBN, Digital Twin)
├── scripts/                # One-liner entry points (infer, train, eval, dashboard)
├── src/                    # Production modules
│   ├── detection/          # YOLOv8 wrapper, SAHI, training
│   ├── tracking/           # ByteTrack wrapper
│   ├── risk_model/         # VOI, vTTC, SSMs, CBN, interaction_graph, Digital Twin
│   ├── pipeline/           # Integrated VistaJFrameProcessor
│   └── utils/              # Geometry, viz, IO
├── tests/                  # Unit tests (VOI, vTTC, CBN, homography, smoke)
├── validation/             # Evidence: benchmarking JSON, VOI correlation PNG, thesis CSV
├── weights/                # Best/last weights (download from Releases)
├── .github/workflows/ci.yml
├── requirements.txt
├── Makefile
└── README.md
```

---

## 🎥 Demo

| Video | Description | Link |
| :--- | :--- | :--- |
| `demo_1.mp4` | Full pipeline: detection → tracking → VOI → vTTC → CBN risk → dashboard alerts | [GitHub Releases](https://github.com/mishrasankar7/VISTA-J/releases) |
| `demo_2.mp4` | Coming soon — SAHI sliced inference on 4K | — |
| `demo_3.mp4` | Coming soon — Counterfactual planner: tree removal simulation | — |

**Watch the demo:** Download `demo_1.mp4` from [GitHub Releases](https://github.com/mishrasankar7/VISTA-J/releases) → run:
```bash
python scripts/infer_video.py --input demo_1.mp4 --output out.mp4
```

---

## 📦 Weights (Download from Releases)

| File | Stage | Source | Size |
| :--- | :--- | :--- | :---: |
| `stage1_visdrone_best.pt` | Stage 1: VisDrone pretraining | YOLOv8m, 100 epochs, SGD, lr=0.01 | ~52 MB |
| `stage2_jatayu_best_FINAL.pt` | Stage 2: JATAYU domain adaptation | YOLOv8m, 30 epochs, SGD, lr=0.01 | ~52 MB |
| `stage3_ijd_best.pt` | Stage 3: IJD fine-tuning | YOLOv8m, 100 epochs, AdamW, lr=5e-4, freeze=6, batch=4 | ~52 MB |
| `VISTA-J_Final_Weights.pt` | Production (copy of stage3 best) | — | ~52 MB |

```bash
# Download all
bash scripts/download_weights.sh
```

---

## 📚 Documentation

| File | Purpose |
| :--- | :--- |
| `docs/proposal.pdf` | Internship proposal |
| `docs/literature_review.pdf` | 8-page review, 7 identified gaps |
| `docs/resume_bullets.md` | Copy-paste ready CV bullets |
| `docs/one_pager.pdf` | Project summary for career fairs |
| `docs/pitch_30sec.txt` / `pitch_3min.txt` | Verbal pitch scripts |
| `docs/conference_submission.md` | Paper status & submission checklist |

---

## ⚙️ Configuration Reference

### Stage 3 Hyperparameters (`configs/hyperparams_stage3_ijd.yaml`)
```yaml
model: yolov8m.pt
data: configs/data_ijd.yaml
epochs: 100
batch: 4
imgsz: 640
optimizer: AdamW
lr0: 5e-4
lrf: 0.01
momentum: 0.937
weight_decay: 5e-4
freeze: 6              # Critical: preserves Stage 2 Indian features
cos_lr: true
augment: true
mosaic: 1.0
mixup: 0.15
copy_paste: 0.1
device: 0
workers: 4
```

### VOI Calibration (`configs/voi_calibration.yaml`)
```yaml
alpha: 0.30
visibility_cone_angle_deg: 60
visibility_cone_depth_m: 20.0
voi_threshold_obstructed: 0.40
```

### Causal BN CPT (`configs/causal_bn_cpt.yaml`)
```yaml
# P(Risk | Visibility, Density, Proximity)
# V: VOI>0.4, D: count>60, P: dist<120px
cpt:
  - [V=0, D=0, P=0]: [0.95, 0.05]  # Safe, Danger
  - [V=0, D=0, P=1]: [0.40, 0.60]
  - [V=0, D=1, P=0]: [0.50, 0.50]
  - [V=0, D=1, P=1]: [0.20, 0.80]
  - [V=1, D=0, P=0]: [0.40, 0.60]
  - [V=1, D=0, P=1]: [0.10, 0.90]
  - [V=1, D=1, P=0]: [0.20, 0.80]
  - [V=1, D=1, P=1]: [0.01, 0.99]  # Worst case: P(Danger)=0.99
```

---

## 🧪 Testing

```bash
# Unit tests
pytest tests/ -v

# Smoke test (end-to-end on 10 frames)
pytest tests/test_pipeline_smoke.py -v

# Lint & format
ruff check src/ scripts/
black src/ scripts/
```

---

## 📝 Limitations & Future Work

| ID | Limitation | Impact | Planned Fix |
| :---: | :--- | :--- | :--- |
| **L1** | Car 62.2% class imbalance → 346 FP on background | Model bias toward Car | Class-weighted loss, targeted collection |
| **L2** | E-rickshaw (11 train), cycle-rickshaw (1 test) | Unreliable evaluation | Expand IJD to 10K frames, 500/class |
| **L3** | Demo on non-Indian footage | Qualitative results not domain-matched | Live DJI deployment in Bhopal/Bhawanipatna |
| **L4** | VOI validation n=10 junctions | Small sample for causal claim | Expand to 50+ junctions, learn CPT from data |
| **L5** | Fixed altitude/nadir assumption | Scale errors if oblique/variable | Homography calibration pipeline |
| **L6** | Expert-specified CPT (not learned) | Correlation-validated, not causality-proven | Learn CPT from accident records (FD3) |
| **L7** | STGT model not validated in paper | Experimental only | Move to `experimental/` folder, mark in docs |

---

## 📄 License

* **Code:** MIT License — see [LICENSE](LICENSE)
* **Dataset (IJD):** CC BY 4.0 — see [data/README.md](data/README.md)
* **Weights:** Same as code (MIT) — derived from Ultralytics (AGPL-3.0) base

---

## 🙏 Acknowledgments

* **Prof. Medipelly Rampavan** (MANIT Bhopal) — Internship supervisor, last author
* **Intern Team:** Pramod Kumar Sahu (1st author, RPW/2026/013), Sanskar Mishra (RPW/2026/019), Amit Kumar Yadav (RPW/2026/002), Mradul Rathore (RPW/2026/011)
* **Datasets:** VisDrone, JATAYU (Kaggle: `pramodsahu9232/jatayu-dataset`), DATS 2022 (Mendeley)
* **Open Source:** Ultralytics, ByteTrack, SAHI, pgmpy, Shapely, OpenCV

---

## 📬 Contact

| Author | Email | Affiliation |
| :--- | :--- | :--- |
| **Pramod Kumar Sahu (1st author)** | pramodsahu9232@gcekbpatna.ac.in / pramodsahu9232@gmail.com | GCE Kalahandi / MANIT Bhopal Intern |
| **Sanskar Mishra** | mishrasanskar1728@gmail.com | KIIT / MANIT Bhopal Intern |
| **Amit Kumar Yadav** | amitkumar88253058@gmail.com | KIIT / MANIT Bhopal Intern |
| **Mradul Rathore** | mradulrathore3@gmail.com | OIST Bhopal / MANIT Bhopal Intern |
| **Prof. Medipelly Rampavan** | medipelly@manit.ac.in | MANIT Bhopal |

---

⭐ **Star this repo if you find it useful for Indian traffic safety research!**

