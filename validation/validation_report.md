# VISTA-J Validation Report

**Project:** VISTA-J: Vision-based Intelligent Safety and Traffic Analysis at Indian Junctions  
**Institution:** MANIT Bhopal (Internship RPW/2026/013)  
**Date:** December 2026  
**Status:** Verified Against Official JSON Logs

---

## 1. Executive Summary

This report consolidates the verified validation metrics for **VISTA-J**, a drone-view traffic safety and risk analysis system designed for uncontrolled Indian junctions. All detection and benchmarking metrics below are sourced directly from `validation/stage3_research_metrics.json` and `validation/final_benchmarking_report.json`.

| Component | Verified Result | Source |
| :--- | :--- | :--- |
| **Detection (Stage 3 — mAP@50)** | **0.5639** (`0.563926`) | `stage3_research_metrics.json` / `final_benchmarking_report.json` |
| **Detection (Stage 3 — mAP@50–95)** | **0.3741** (`0.374116`) | `stage3_research_metrics.json` / `final_benchmarking_report.json` |
| **Precision** | **0.8599** (`0.859937`) | `stage3_research_metrics.json` |
| **Recall** | **0.4975** (`0.497469`) | `stage3_research_metrics.json` |
| **Inference Latency** | **24.24 ms / frame** | `final_benchmarking_report.json` |
| **Throughput** | **41.3 FPS** | `final_benchmarking_report.json` |
| **Evaluated Classes** | **8 official classes** | `final_benchmarking_report.json` |
| **Hardware Platform** | **NVIDIA GeForce RTX 3050 (8GB)** | `final_benchmarking_report.json` |

---

## 2. Detection Validation (Stage 3 — IJD Fine-tuning)

### 2.1 Overall Metrics

| Metric | Value |
| :--- | :--- |
| **Research Stage** | Stage 3 — IJD Final Fine-tuning |
| **Integrated Component** | Solution 5 — Final Integrated Framework |
| **mAP@50** | **0.5639** |
| **mAP@50–95** | **0.3741** |
| **Precision** | **0.8599** |
| **Recall** | **0.4975** |

### 2.2 Per-Class AP@50 (8 Official Classes)

| Class | AP@50 |
| :--- | :--- |
| Pedestrian | **0.8427** |
| Car | **0.8216** |
| Auto-rickshaw | **0.7548** |
| E-rickshaw | **0.6257** |
| Bus | **0.6057** |
| Bicycle | **0.4950** |
| Motorcycle | **0.3660** |
| Cycle-rickshaw | **0.0000** |
| **Mean (mAP@50)** | **0.5639** |

> **Note:** `cycle_rickshaw` records `0.0000` AP@50 due to extreme class underrepresentation in the evaluation split. `truck` and `tractor-trolley` are excluded from this 8-class benchmark.

### 2.3 Training Configuration

| Parameter | Value |
| :--- | :--- |
| **Model** | YOLOv8m |
| **Pipeline** | 3-stage progressive transfer learning (VisDrone → JATAYU → IJD) |
| **Batch Size** | 4 (RTX 3050 8GB VRAM) |
| **Image Size** | 640×640 |
| **Epochs** | 100 |
| **Mixed Precision (AMP)** | Enabled |

*(Full training arguments are stored in `configs/args.yaml` and `configs/hyperparams_stage3_ijd.yaml`.)*

---

## 3. System Components Overview

* **VOI (Visibility Occlusion Index):** Geometric occlusion metric calibrated via `configs/voi_calibration.yaml`. Validation plot stored at `docs/images/VOI_Validation_Correlation.png`.
* **vTTC & Surrogate Safety Measures (SSM):** Implemented in `src/risk_model/vttc.py` and `src/risk_model/ssm.py` to capture occlusion-adjusted collision time.
* **Causal Bayesian Network (CBN):** CPT and prior configurations stored in `configs/causal_bn_cpt.yaml` and implemented in `src/risk_model/causal_bn.py`.
* **Adaptive Digital Twin:** Implemented in `src/risk_model/digital_twin.py` with spatial interaction graphs in `src/risk_model/interaction_graph.py`.
* **STGT Model:** Implemented in `src/risk_model/stgt.py` (experimental).

---

## 4. Deployment & Runtime Benchmark

| Parameter | Value |
| :--- | :--- |
| **Hardware Platform** | NVIDIA GeForce RTX 3050 |
| **Inference Latency** | **24.24 ms / frame** |
| **Throughput** | **41.3 FPS** |
| **Real-Time Capable** | Yes (>30 FPS on consumer GPU) |

---

## 5. Limitations & Known Issues

1. **Class Imbalance:** `cycle_rickshaw` (`0.0000` AP@50) and `motorcycle` (`0.3660` AP@50) suffer from limited representation and small apparent pixel size in drone imagery.
2. **Excluded Classes:** `truck` and `tractor-trolley` are not part of the verified 8-class benchmark reported in `final_benchmarking_report.json`.
3. **Experimental Module:** STGT (`src/risk_model/stgt.py`) remains experimental.
4. **External Generalization:** Live deployment and additional junction calibration across Indian cities are planned future work.

---

## 6. Reproducibility & Repository Checklist

| Artifact | Location | Status |
| :--- | :--- | :--- |
| Stage 3 Research Metrics | `validation/stage3_research_metrics.json` | ✅ Present |
| Final Benchmarking Report | `validation/final_benchmarking_report.json` | ✅ Present |
| Research Results JSON | `validation/vista_j_research_results.json` | ✅ Present |
| Training Results CSV | `validation/results.csv` | ✅ Present |
| Final Thesis Summary CSV | `docs/VISTA_J_FINAL_THESIS_SUMMARY.csv` | ✅ Present |
| Evaluation Curves & Plots | `docs/images/` | ✅ Present |
| Demo GIF | `assets/demo.gif` | ✅ Present |
| Architecture Documentation | `docs/architecture.md` | ✅ Present |
| Literature Review | `docs/literature_review.md` | ✅ Present |
| Project One-Pager | `docs/one_pager.pdf` | ✅ Present |
| Dataset & Hyperparam Configs | `configs/` | ✅ Present |
| Weights Instructions | `weights/README.md` | ✅ Present |
| Model Weights | GitHub Release `weights-v1` | ✅ Published |
| Training Checkpoints | GitHub Release `checkpoints-v1` | ✅ Published |
| Demo Videos | GitHub Release `demo-v1` | ✅ Published |
| Research Visualizations | GitHub Release `research-visualizations-v1` | ✅ Published |

---

## 7. Conclusion

VISTA-J achieves **0.5639 mAP@50**, **0.3741 mAP@50–95**, **0.8599 Precision**, and **0.4975 Recall** across 8 official traffic classes while running at **24.24 ms/frame (41.3 FPS)** on an **NVIDIA GeForce RTX 3050**. All figures in this report are synchronized with the repository's verified JSON logs.

---

**Prepared by:** VISTA-J Team (Pramod Kumar Sahu, Sanskar Mishra, Amit Kumar Yadav, Mradul Rathore)  
**Supervisor:** Prof. Medipelly Rampavan, MANIT Bhopal  
**Date:** December 2026
