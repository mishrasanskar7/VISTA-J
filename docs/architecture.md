# VISTA-J System Architecture

**Version**: 1.0  
**Project**: VISTA-J: Vision-based Intelligent Safety and Traffic Analysis at Indian Junctions  
**Paper**: Manuscript in preparation

---

## 1. High-Level Architecture

```mermaid
flowchart LR
    subgraph Input
        A[Drone MP4\nConsumer Drone]
    end
    
    subgraph Detection
        B[YOLOv8m + SAHI\nDetection]
        B1[Stage 1: VisDrone\n100 epochs, SGD]
        B2[Stage 2: JATAYU\n30 epochs, SGD]
        B3[Stage 3: IJD\n100 epochs, AdamW]
        B4[SAHI Sliced\nInference]
    end
    
    subgraph Tracking
        C[ByteTrack\nTracking]
        C1[Ultralytics BYTETracker]
        C2[Kalman Filter]
        C3[30-frame Buffer]
    end
    
    subgraph Geometry
        D[Homography\nPixel → Meter]
        D1[4-point Calibration]
        D2[RANSAC Robust]
        D3[px_to_meters]
    end
    
    subgraph Risk["Risk Modeling"]
        E[VOI Calculator\nGeometric Cone]
        F[vTTC + SSM\nConflict Metrics]
        G[Causal BN\nExplainable XAI]
        H[Digital Twin\nMonte Carlo BEV]
    end
    
    subgraph Output
        I[Command Center\nDashboard]
        I1[Risk Alerts]
        I2[Counterfactual\nWhat-If]
        I3[Risk Events Log]
    end
    
    A --> B --> C --> D --> E
    D --> F
    E --> G
    F --> G
    G --> H
    H --> I
    E --> I
    F --> I
    G --> I
    
    style A fill:#e1f5fe
    style I fill:#c8e6c9
    style H fill:#fff3e0
    style G fill:#fce4ec
```

---

## 2. Component Descriptions

### 2.1 Detection Module (`src/detection/`)

| Component | File | Description |
| :--- | :--- | :--- |
| `VISTAJDetector` | `model.py` | YOLOv8m wrapper with `predict()`/`detect()` interface |
| `SAHIInferencer` | `model.py` | SAHI sliced inference for 4K frames |
| `train_yolo()` | `train.py` | Training wrapper with Stage 3 hyperparams |

**Key Specs:**
* Backbone: YOLOv8m (25.8M params)
* 3-Stage Transfer Learning: VisDrone → JATAYU → IJD
* Stage 3: AdamW, `lr=5e-4`, `freeze=6`, `batch=4`, 100 epochs
* SAHI: 640×640 slices, 20% overlap, NMS postprocess

### 2.2 Tracking Module (`src/tracking/`)

| Component | File | Description |
| :--- | :--- | :--- |
| `ByteTrackWrapper` | `bytetrack_wrapper.py` | Ultralytics BYTETracker wrapper |

**Configuration (matches paper):**
* `track_thresh=0.25` (low-confidence retention)
* `track_buffer=30` (1-second occlusion handling)
* `match_thresh=0.8` (IoU matching threshold)
* `frame_rate=30` (30 FPS video)

**Output Format (matches `core.py` expectations):**
```python
{
    "track_id": int,
    "bbox": [x1, y1, x2, y2],      # xyxy format
    "bbox_cxcy": (cx, cy),          # center point
    "class_id": int,
    "confidence": float,
    "conf": float,                  # alias
    "cls": int,                     # alias
    "cls_name": str,
    "confirmed": True
}
```

### 2.3 Pipeline Core (`src/pipeline/core.py`)

| Component | Description |
| :--- | :--- |
| `PipelineConfig` | Dataclass with all hyperparameters |
| `VistaJFrameProcessor` | Main orchestrator: detect → track → homography → VOI → SSM → CBN → Digital Twin |
| `FrameResult` | Dataclass with all per-frame outputs |

**Processing Flow (per frame):**
```text
Frame (BGR)
    │
    ├─► VISTAJDetector.detect() → detections (xyxy, conf, cls, cls_name)
    │
    ├─► ByteTrackWrapper.update() → tracks (track_id, bbox, class_id, confidence)
    │
    ├─► Homography (px_to_meters) → tracks_world (pos_m, vel_m)
    │
    ├─► VOICalculator → voi_per_lane (per approach lane)
    │
    ├─► SSMFeatureExtractor → conflict_pairs, pair_ssm (8-dim features)
    │
    ├─► CausalBN → conflict_probs (P(Danger|VOI, Density, Proximity))
    │
    ├─► Digital Twin → twin_forecasts (Monte Carlo risk forecast)
    │
    └─► FrameResult (all above + annotated_frame)
```

### 2.4 Risk Models (`src/risk_model/`)

| Module | File | Purpose |
| :--- | :--- | :--- |
| VOI Calculator | `voi.py` | Geometric visibility cone (60°, 20m) ∩ occlusion polygons |
| vTTC/SSM | `vttc.py` | TTC, `vTTC=TTC×(1−VOI)`, DRAC, PET, DPET |
| SSM Features | `ssm.py` | 8-dim feature matrix: `[TTC, vTTC, DRAC, VOI, speed1, speed2, class1, class2]` |
| Causal BN | `causal_bn.py` | 4-node CBN (`V,D,P→Risk`), `VariableElimination`, counterfactuals |
| Digital Twin | `digital_twin.py` | Monte Carlo BEV + counterfactual planner (placeholder) |
| STGT | `stgt.py` | Experimental: LSTM + Spatial FC for conflict prediction |

**Key Formulas:**
```text
VOI = area(cone ∩ occlusions) / cone_area
vTTC = TTC × (1 − VOI) ← Paper Eq 2
DRAC = relative_speed / TTC
PET = |t_exit_1 − t_enter_2| at conflict point
```

### 2.5 Causal Bayesian Network

**Graph Structure:**
```text
VOI ──────┐
          ├─→ Conflict
Density ───┤
          ├─→ Conflict
Proximity ─┘
```

**Discretization (Paper Table X):**

| Variable | Threshold | States |
| :--- | :--- | :--- |
| VOI | > 0.40 | 0=Clear, 1=Obstructed |
| Density | > 60 vehicles | 0=Normal, 1=High |
| Proximity | < 120 px | 0=Safe, 1=Dangerous |

**CPT (Paper Table XI):** `P(Conflict=1 | V, D, P)`

| V | D | P | P(Danger) |
| :-: | :-: | :-: | :-: |
| 0 | 0 | 0 | 0.05 |
| 0 | 0 | 1 | 0.60 |
| 0 | 1 | 0 | 0.50 |
| 0 | 1 | 1 | 0.80 |
| 1 | 0 | 0 | 0.60 |
| 1 | 0 | 1 | 0.90 |
| 1 | 1 | 0 | 0.80 |
| 1 | 1 | 1 | 0.99 |

* **Inference:** `VariableElimination` (`pgmpy`)
* **Counterfactual:** do-calculus via evidence override

### 2.6 Digital Twin (Placeholder)

| Component | Status |
| :--- | :--- |
| 2D BEV Monte Carlo | Interface defined |
| Trajectory Sampler | `ConstantVelocitySampler` (baseline) |
| Counterfactual Queries | Interface defined |
| Dashboard Data | Implemented |

> **Note:** Paper describes concept (Section III-F); implementation pending.

### 2.7 Interaction Graph

| Module | File | Purpose |
| :--- | :--- | :--- |
| `SpatialInteractionGraph` | `interaction_graph.py` | Graph `G=(V,E)` where `V=vehicles`, `E=conflicts (risk>0.6)` |

**Visualization:** Green → Yellow → Red edges based on risk weight

---

## 3. Data Flow Summary

```text
Drone      ──(MP4 frames)──► Detect
Detect     ──(detections: xyxy, conf, cls)──► Track
Track      ──(tracks: track_id, bbox, class)──► Geo
Geo        ──(tracks_world: pos_m, vel_m)──► VOI
VOI        ──(voi_per_lane, tracks_world)──► SSM
SSM        ──(conflict_pairs, pair_ssm, voi_per_lane)──► CBN
CBN        ──(conflict_probs, tracks_world)──► Twin
Twin       ──(forecasts, risk_events)──► Dashboard
CBN        ──(conflict_probs, explanations)──► Dashboard
SSM        ──(interaction_graph)──► Dashboard
```

---

## 4. Configuration Files

| File | Purpose |
| :--- | :--- |
| `configs/data_ijd.yaml` | IJD dataset (12 classes in config; 8 benchmarked classes in verified reports, 777/252/100 splits) |
| `configs/hyperparams_stage3_ijd.yaml` | Stage 3 training hyperparams |
| `configs/sahi_inference.yaml` | SAHI slicing parameters |
| `configs/voi_calibration.yaml` | VOI cone params (60°, 20m, α=0.30) |
| `configs/causal_bn_cpt.yaml` | CBN CPT + priors + thresholds |

> **Benchmark Class Note:** Verified metrics in `validation/final_benchmarking_report.json` report 8 classes (`pedestrian`, `car`, `auto_rickshaw`, `e_rickshaw`, `bus`, `bicycle`, `motorcycle`, `cycle_rickshaw`) alongside the 12-class `configs/data_ijd.yaml` definition.

---

## 5. Deployment Architecture

```text
Edge Device: RTX 3050 8GB
Drone MP4
  → YOLOv8m + SAHI
  → ByteTrack
  → Homography
  → VOI + vTTC + SSM
  → Causal BN
  → Digital Twin
  → Dashboard (Risk Alerts | Risk Events Log | Counterfactual What-If)
```

**Performance Targets (Achieved):**
* Latency: 24.24 ms/frame (41.3 FPS)
* VRAM: 2.4 GB / 8 GB (RTX 3050)
* RAM: 1.2 GB
* Model Size: ~45.8 MB (YOLOv8m checkpoint)
* Stage 3 IJD Metrics: mAP@50 = 0.5639 (0.5639263076187522), mAP@50-95 = 0.3741 (0.3741161708662083), Precision = 0.8599 (0.8599367688037225), Recall = 0.4975 (0.49746857442744913)

---

## 6. Data Structures

### `FrameResult` (per frame)
```python
@dataclass
class FrameResult:
    frame_idx: int
    timestamp: float
    detections: List[Dict]           # Raw YOLO detections
    tracks: List[Dict]               # ByteTrack tracks (pixel)
    tracks_world: List[Dict]         # Tracks with pos_m, vel_m
    voi_per_lane: Dict[str, float]   # VOI per approach lane
    ssm_features: np.ndarray         # (N_pairs, 8)
    conflict_pairs: List[Tuple]      # (id1, id2) within 15m
    pair_ssm: List[Dict]             # SSM per pair
    conflict_probs: Dict[Tuple, float]  # CBN P(Danger)
    twin_forecasts: Dict[Tuple, float]  # Digital Twin risk
    annotated_frame: np.ndarray      # BGR with overlay
    processing_time_ms: float
```

### Track Format (ByteTrack output)
```python
{
    "track_id": int,
    "bbox": [x1, y1, x2, y2],      # xyxy pixels
    "bbox_cxcy": (cx, cy),          # center in pixels
    "class_id": int,
    "confidence": float,
    "conf": float,                  # alias
    "cls": int,                     # alias
    "cls_name": str,
    "confirmed": bool
}
```

### SSM Feature Vector (8-dim)
```text
[TTC, vTTC, DRAC, VOI, speed1, speed2, class1, class2]
```

---

## 7. File Structure

```text
VISTA-J/
├── assets/                     # Demo videos, diagrams
├── configs/                    # 5 YAML configs
├── data/                       # Dataset (not in git)
├── docs/                       # Architecture, ablation, tables
├── notebooks/                  # 2 Jupyter notebooks
├── scripts/                    # 6 CLI entry points
├── src/
│   ├── detection/              # YOLOv8 + SAHI
│   ├── tracking/               # ByteTrack wrapper
│   ├── pipeline/               # Core processor
│   ├── risk_model/             # VOI, vTTC, SSM, CBN, Digital Twin
│   └── utils/                  # Geometry, IO, Viz
├── tests/                      # 3 test files
├── validation/                 # Metrics, reports, events
├── weights/                    # README.md only (weights in Releases)
├── .github/workflows/ci.yml    # CI pipeline
├── Makefile                    # Common commands
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 8. CI/CD Pipeline

```yaml
# .github/workflows/ci.yml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: '3.11'}
      - run: pip install -r requirements.txt
      - run: ruff check src/ scripts/
      - run: pytest tests/ -v --tb=short
      - run: python -c "from src.pipeline.core import VistaJFrameProcessor; print('Import OK')"
```

---

## 9. Makefile Commands

```makefile
# Common commands
test:             pytest tests/ -v
lint:             ruff check src/ scripts/
format:           black src/ scripts/
infer:            python scripts/infer_video.py --input assets/vista_j_final_planning_report.mp4 --output outputs/vista_j_final_planning_report_annotated.mp4 --weights weights/VISTA_J_FINAL.pt
train-stage3:     python scripts/train_stage3.py --data configs/data_ijd.yaml --hyp configs/hyperparams_stage3_ijd.yaml --weights weights/stage2_jatayu_best_FINAL.pt
download-weights: bash scripts/download_weights.sh
clean:            rm -rf __pycache__ .pytest_cache .mypy_cache outputs/*.mp4
```

---

## 10. Demo Videos (Available in Release `demo-v1`)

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

**Document Version:** 1.0  
**Last Updated:** December 2026  
**Maintainer:** VISTA-J Team
