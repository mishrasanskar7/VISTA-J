# VISTA-J: Vision-based Intelligent Safety & Traffic Analysis at Indian Junctions

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch)](https://pytorch.org) [![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-green?logo=ultralytics)](https://github.com/ultralytics/ultralytics) [![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-orange)](https://github.com/ifzhang/ByteTrack) [![pgmpy](https://img.shields.io/badge/Causal-pgmpy-purple)](https://github.com/pgmpy/pgmpy) [![SAHI](https://img.shields.io/badge/SAHI-Sliced%20Inference-teal)](https://github.com/obss/sahi) [![License: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)

> **Computer Vision Research Project | MANIT Bhopal Summer Internship 2026**
>
> **End-to-end drone-view traffic safety system for Indian uncontrolled junctions:** Detection → Tracking → Visibility Obstruction Index (VOI) → vTTC Conflict Analysis → Causal Bayesian XAI → Adaptive Digital Twin → Command Center Dashboard.

![VISTA-J Demo](assets/demo.gif)

---

## 🎯 Key Results at a Glance

All detection and runtime metrics below are verified against `validation/stage3_research_metrics.json` and `validation/final_benchmarking_report.json`.

| Metric | Value | Source / Context |
| :--- | :--- | :--- |
| **Detection mAP@50** | **0.5639** | Stage 3 IJD fine-tuning (8 official classes) |
| **Detection mAP@50–95** | **0.3741** | `stage3_research_metrics.json` |
| **Precision / Recall** | **0.8599 / 0.4975** | `stage3_research_metrics.json` |
| **Inference Latency** | **24.24 ms/frame (41.3 FPS)** | NVIDIA GeForce RTX 3050 (8GB) |
| **Real-Time Capable** | **Yes (>30 FPS)** | Consumer laptop GPU |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Drone MP4"] --> B["YOLOv8 + SAHI<br/>Detection"]
    B --> C["ByteTrack<br/>Tracking"]
    C --> D["Homography<br/>Pixel to Meter"]
    D --> E["VOI Calculator<br/>Geometric Cone + Occlusion"]
    D --> F["vTTC + SSMs<br/>Conflict Metrics"]
    E --> G["Causal Bayesian<br/>Network XAI"]
    F --> G
    G --> H["Counterfactual<br/>Planner"]
    H --> I["Adaptive Digital Twin<br/>Monte Carlo BEV"]
    I --> J["Command Center<br/>Dashboard"]
    style A fill:#e1f5fe
    style J fill:#c8e6c9
```

---

## 🚀 Quickstart

### Prerequisites

* Python 3.10+ (trained locally on Python 3.10 + CUDA 12.1; CI runs on Python 3.11)
* CUDA 11.8+ (for GPU) or CPU-only
* 4 GB RAM minimum

### Install

```bash
git clone [https://github.com/mishrasanskar7/VISTA-J.git](https://github.com/mishrasanskar7/VISTA-J.git)
cd VISTA-J
pip install -r requirements.txt
# For experimental STGT:
pip install torch-geometric==2.6.1
```

> **Dependency Note:** `requirements.txt` pins `opencv-python==4.8.1.78` for compatibility with `sahi==0.11.16` (which requires `opencv-python<=4.9`).

### ⚠️ Windows Users

> **Make is a Unix tool** — it doesn't work in Windows `cmd.exe` or PowerShell by default.

* For the original local Windows GPU environment setup (Python 3.10, CUDA 12.1), see **[docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md)**.
* For running `Makefile` commands on Windows, use **Git Bash** (installed with [Git for Windows](https://git-scm.com/download/win)):

```bash
# Open Git Bash, then:
cd path/to/VISTA-J
make help
make infer INPUT_VIDEO=assets/vista_j_final_planning_report.mp4
```

Or use **VS Code → Terminal → Select Git Bash as default shell**.\
**Alternative:** WSL2 (`wsl --install`) or `mingw32-make` (via `choco install mingw`).

### Download Weights (from Releases)

```bash
bash scripts/download_weights.sh
# Downloads the release zips and extracts the .pt files into weights/
```

### Run Demo on Your Video

```bash
# Option 1: Single video inference (full pipeline)
python scripts/infer_video.py \
  --input assets/vista_j_final_planning_report.mp4 \
  --output outputs/vista_j_final_planning_report_annotated.mp4 \
  --weights weights/VISTA_J_FINAL.pt \
  --config configs/sahi_inference.yaml

# Option 2: SAHI sliced inference for 4K input
python scripts/infer_sahi.py \
  --input assets/vista_j_final_planning_report.mp4 \
  --output outputs/vista_j_final_planning_report_sahi.mp4 \
  --weights weights/VISTA_J_FINAL.pt
```

### Train Stage 3 (IJD Fine-tuning)

```bash
python scripts/train_stage3.py \
  --data configs/data_ijd.yaml \
  --hyp configs/hyperparams_stage3_ijd.yaml \
  --weights weights/stage2_jatayu_best_FINAL.pt \
  --epochs 100 --batch 4 --device 0
```

### Train STGT (Experimental)

```bash
python scripts/train_stgt.py
```

---

## 📊 Verified Results

### Per-Class AP@50 (8 Official Classes)

| Class | AP@50 |
| :--- | :---: |
| Pedestrian | **0.8427** |
| Car | **0.8216** |
| Auto-rickshaw | **0.7548** |
| E-rickshaw | **0.6257** |
| Bus | **0.6057** |
| Bicycle | **0.4950** |
| Motorcycle | **0.3660** |
| Cycle-rickshaw | **0.0000** |
| **Overall mAP@50** | **0.5639** |
| **Overall mAP@50–95** | **0.3741** |
| **Precision / Recall** | **0.8599 / 0.4975** |

> **Note:** `cycle_rickshaw` records `0.0000` AP@50 due to extreme class underrepresentation in the evaluation split. `truck` and `tractor-trolley` are excluded from this 8-class benchmark. See [validation/validation_report.md](validation/validation_report.md) for the full report and [docs/images/](docs/images/) for evaluation curves (PR, F1, Precision, Recall, Confusion Matrix, and VOI Correlation).

---

## 🧠 System Components

| \# | Component | Module / Description |
| :---: | :--- | :--- |
| **1** | **Detection (YOLOv8m + 3-Stage TL + SAHI)** | `src/detection/` — VisDrone → JATAYU → IJD progressive transfer learning with SAHI sliced inference for small objects |
| **2** | **Multi-Object Tracking (ByteTrack)** | `src/tracking/bytetrack_wrapper.py` — Consistent ID assignment across frames for trajectory extraction |
| **3** | **Visibility Obstruction Index (VOI)** | `src/risk_model/voi.py` — Geometric viewshed occlusion metric calibrated via `configs/voi_calibration.yaml` |
| **4** | **vTTC & Surrogate Safety Measures (SSM)** | `src/risk_model/vttc.py`, `src/risk_model/ssm.py` — Occlusion-adjusted Time-to-Collision and spatial interaction graphs (`src/risk_model/interaction_graph.py`) |
| **5** | **Causal Bayesian Network (CBN)** | `src/risk_model/causal_bn.py` — 4-node CBN (`Visibility`, `Density`, `Proximity` → `Risk`) using CPT in `configs/causal_bn_cpt.yaml` |
| **6** | **Adaptive Digital Twin & STGT** | `src/risk_model/digital_twin.py` (Monte Carlo BEV simulation) and `src/risk_model/stgt.py` (experimental) |

---

## 🗂️ Dataset & Annotation

* **Sources:** VisDrone, JATAYU (Kaggle: `pramodsahu9232/jatayu-dataset`), DATS 2022 (Mendeley)
* **Annotation Workflow:** Raw traffic frames were labeled in **Roboflow** using a **human-in-the-loop workflow** — initial bounding boxes were generated via auto-annotation, followed by manual review and correction for missed, misaligned, or misclassified objects.

---

## 📁 Repository Structure

```text
VISTA-J/
├── .github/workflows/ci.yml        # CI workflow (Python 3.11)
├── assets/                         # Demo GIF (demo.gif)
├── configs/                        # YAML configs (args, data_ijd, hyperparams_stage3_ijd, SAHI, VOI, CBN)
├── docs/                           # Architecture, setup guide, literature review, one-pager PDF, summary CSV
│   ├── WINDOWS_SETUP.md            # Original local Windows GPU environment setup (Python 3.10, CUDA 12.1)
│   └── images/                     # Evaluation curves (F1, PR, P, R), confusion matrices, VOI correlation
│       └── lr/                     # Literature review reference figures
├── notebooks/                      # 2 notebooks (01_train_stage3.ipynb, 02_inference_demo.ipynb)
├── scripts/                        # Entry points (download_weights, infer_sahi, infer_video, train_stage3, train_stgt)
├── src/                            # Production modules
│   ├── detection/                  # YOLOv8 wrapper & training (model.py, train.py)
│   ├── pipeline/                   # Integrated pipeline (core.py)
│   ├── risk_model/                 # VOI, vTTC, SSM, CBN, interaction_graph, Digital Twin, STGT
│   ├── tracking/                   # ByteTrack wrapper (bytetrack_wrapper.py)
│   └── utils/                      # Geometry, IO, and visualization utilities
├── tests/                          # Unit tests (test_causal_bn.py, test_geometry.py, test_pipeline.py)
├── validation/                     # Verified metrics JSONs, results.csv, validation_report.md
├── weights/                        # Weights download instructions (README.md; binaries in Releases)
├── .gitignore
├── LICENSE
├── Makefile
├── requirements.txt
└── README.md
```

---

## 🎥 Demo Videos (Available in Release `demo-v1`)

| Video File | Description | Size |
| :--- | :--- | :---: |
| `vista_j_final_planning_report.mp4` | Final planning report walkthrough | 93.7 MB |
| `vista_j_interaction_graph.mp4` | Spatial interaction graph visualization | 105 MB |
| `vista_j_dashboard_complete.mp4` | Command center dashboard demo | 22.1 MB |
| `vista_j_planning_tool.mp4` | Planning tool demonstration | 109 MB |
| `vista_j_conflict_prediction.mp4` | Conflict prediction & risk overlay | 108 MB |
| `vista_j_digital_twin.mp4` | Adaptive digital twin simulation | 121 MB |
| `vista_j_research_complete.mp4` | Complete research pipeline walkthrough | 116 MB |
| `vista_j_research_final.mp4` | Final research results summary | 116 MB |
| `vista_j_corrected_final.mp4` | Corrected final pipeline output | 117 MB |
| `vista_j_final_analysis.mp4` | Final analysis & results | 124 MB |

> **Download:** [Release `demo-v1`](https://github.com/mishrasanskar7/VISTA-J/releases/tag/demo-v1) → `vista_j_demo_videos.zip` (1.0 GB)

---

## 📦 Weights (Download from Release `weights-v1`)

| Uploaded Zip | Extracts To | Purpose | Used In Commands As | Size |
| :--- | :--- | :--- | :--- | :---: |
| `stage2_jatayu_best_FINAL.zip` | `stage2_jatayu_best_FINAL.pt` | Stage 2 JATAYU checkpoint (init for Stage 3) | `weights/stage2_jatayu_best_FINAL.pt` | 45.8 MB |
| `stage3_ijd_best.zip` | `best.pt` | Stage 3 (IJD) best checkpoint — **Main weight** (mAP@50=0.5639) | `weights/best.pt` | 45.8 MB |
| `stage3_ijd_last.zip` | `last.pt` | Stage 3 (IJD) last epoch checkpoint | `weights/last.pt` | 45.8 MB |
| `vista_j_final.zip` | `VISTA_J_FINAL.pt` | **Production model** (alias of `best.pt`) | `weights/VISTA_J_FINAL.pt` | 45.8 MB |

> **Note:** `Stage1_VisDrone.zip` (186 bytes) is a placeholder — Stage 1 VisDrone weights are not included in this release.

> **Download:** [Release `weights-v1`](https://github.com/mishrasanskar7/VISTA-J/releases/tag/weights-v1)

```bash
# Download & extract all weights automatically
bash scripts/download_weights.sh
```

---

## 📚 Documentation

| File | Purpose |
| :--- | :--- |
| [docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md) | Original local Windows GPU environment setup guide (Python 3.10, CUDA 12.1) |
| [validation/validation_report.md](validation/validation_report.md) | Verified metrics, per-class AP@50, and reproducibility checklist |
| [docs/architecture.md](docs/architecture.md) | System architecture documentation |
| [docs/literature_review.md](docs/literature_review.md) | Literature review and research gaps |
| [docs/one_pager.pdf](docs/one_pager.pdf) | Project summary for portfolios and career fairs |
| [docs/VISTA_J_FINAL_THESIS_SUMMARY.csv](docs/VISTA_J_FINAL_THESIS_SUMMARY.csv) | Final summary data table |
| [weights/README.md](weights/README.md) | Model weights download instructions |

---

## ⚙️ Configuration Reference

Full training and calibration YAML files are stored in `configs/`:

* `configs/args.yaml` — Training arguments log
* `configs/data_ijd.yaml` — Dataset paths and class configuration
* `configs/hyperparams_stage3_ijd.yaml` — Stage 3 fine-tuning hyperparameters
* `configs/sahi_inference.yaml` — SAHI sliced inference settings
* `configs/voi_calibration.yaml` — Visibility Obstruction Index calibration
* `configs/causal_bn_cpt.yaml` — Causal Bayesian Network CPT and priors

---

## 🧪 Testing

```bash
# Unit tests
pytest tests/ -v

# Pipeline test
pytest tests/test_pipeline.py -v

# Lint & format (matches CI)
ruff check src/ scripts/
ruff format --check src/ scripts/
```

---

## 📝 Limitations & Future Work

1. **Class Imbalance:** `cycle_rickshaw` (`0.0000` AP@50) and `motorcycle` (`0.3660` AP@50) suffer from limited representation and small apparent pixel size in drone imagery.
2. **Excluded Classes:** `truck` and `tractor-trolley` are not part of the verified 8-class benchmark reported in `validation/final_benchmarking_report.json`.
3. **Experimental Module:** STGT (`src/risk_model/stgt.py`) remains experimental.
4. **External Generalization:** Live deployment and additional junction calibration across Indian cities are planned future work.

---

## 📄 License

* **Code:** MIT License — see [LICENSE](LICENSE)
* **Weights:** Same as code (MIT) — derived from Ultralytics (AGPL-3.0) base

---

## 🙏 Acknowledgments

* **Prof. Medipelly Rampavan** (MANIT Bhopal) — Internship supervisor
* **Intern Team:** Pramod Kumar Sahu (RPW/2026/013), Sanskar Mishra (RPW/2026/019), Amit Kumar Yadav (RPW/2026/002), Mradul Rathore (RPW/2026/011)
* **Datasets:** VisDrone, JATAYU (Kaggle: `pramodsahu9232/jatayu-dataset`), DATS 2022 (Mendeley)
* **Open Source:** Ultralytics, ByteTrack, SAHI, pgmpy, Shapely, OpenCV

---

## 📬 Contact

| Author | Email | Affiliation |
| :--- | :--- | :--- |
| **Pramod Kumar Sahu** | pramodsahu9232@gcekbpatna.ac.in / pramodsahu9232@gmail.com | GCE Kalahandi / MANIT Bhopal Intern |
| **Sanskar Mishra** | mishrasanskar1728@gmail.com | KIIT / MANIT Bhopal Intern |
| **Amit Kumar Yadav** | amitkumar88253058@gmail.com | KIIT / MANIT Bhopal Intern |
| **Mradul Rathore** | mradulrathore3@gmail.com | OIST Bhopal / MANIT Bhopal Intern |
| **Prof. Medipelly Rampavan** | medipelly@manit.ac.in | MANIT Bhopal |

---

⭐ **Star this repo if you find it useful for Indian traffic safety research!**
