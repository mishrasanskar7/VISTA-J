# VISTA-J Makefile
# Common commands for development, testing, training, and inference

.PHONY: help install test lint format clean infer infer-sahi train-stage3 train-stgt download-weights validate docs

# Default target
.DEFAULT_GOAL := help

# Python and paths
PYTHON := python
PIP := pip
SRC := src
TESTS := tests
CONFIGS := configs
SCRIPTS := scripts
WEIGHTS := weights
OUTPUTS := outputs
ASSETS := assets
DOCS := docs
VALIDATION := validation

# Python executable
PY := python

# Default configs
DATA_YAML := $(CONFIGS)/data_ijd.yaml
HYP_YAML := $(CONFIGS)/hyperparams_stage3_ijd.yaml
SAHI_YAML := $(CONFIGS)/sahi_inference.yaml
STAGE2_WEIGHTS := $(WEIGHTS)/stage2_jatayu_best_FINAL.pt
STAGE3_WEIGHTS := $(WEIGHTS)/best.pt
FINAL_WEIGHTS := $(WEIGHTS)/VISTA_J_FINAL.pt

# Default inference args
INPUT_VIDEO ?= $(ASSETS)/vista_j_final_planning_report.mp4
OUTPUT_VIDEO ?= $(OUTPUTS)/vista_j_final_planning_report_annotated.mp4
HOMOGRAPHY ?= configs/homography_demo.npy

# ============================================================
# Help
# ============================================================

help:
	@echo "VISTA-J Makefile - Available Commands:"
	@echo ""
	@echo "  Setup & Install:"
	@echo "  make install          - Install all dependencies"
	@echo "  make download-weights - Download model weights from GitHub Releases"
	@echo ""
	@echo "  Development:"
	@echo "  make lint             - Run Ruff linter"
	@echo "  make format           - Format code with Black"
	@echo "  make test             - Run all unit tests"
	@echo "  make test-cov         - Run tests with coverage"
	@echo ""
	@echo "  Training:"
	@echo "  make train-stage3     - Train Stage 3 (IJD fine-tuning)"
	@echo "  make train-stgt       - Train STGT risk model (experimental)"
	@echo ""
	@echo "  Inference:"
	@echo "  make infer            - Run full pipeline on video"
	@echo "  make infer-sahi       - Run SAHI sliced inference"
	@echo ""
	@echo "  Validation & Docs:"
	@echo "  make validate         - Run validation scripts"
	@echo "  make docs             - Generate documentation"
	@echo ""
	@echo "  Maintenance:"
	@echo "  make clean            - Clean build artifacts"
	@echo "  make clean-all        - Clean everything including outputs"
	@echo ""
	@echo "  CI/CD:"
	@echo "  make ci               - Run full CI pipeline locally"

# ============================================================
# Setup & Install
# ============================================================

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install pytest pytest-cov ruff black

download-weights:
	@echo "Downloading weights from GitHub Releases..."
	bash $(SCRIPTS)/download_weights.sh

# ============================================================
# Development
# ============================================================

lint:
	ruff check $(SRC) $(SCRIPTS) --output-format=github
	ruff format --check $(SRC) $(SCRIPTS)

format:
	black $(SRC) $(SCRIPTS)
	ruff format $(SRC) $(SCRIPTS)

test:
	pytest $(TESTS) -v --tb=short

test-cov:
	pytest $(TESTS) -v --tb=short --cov=$(SRC) --cov-report=term-missing --cov-report=xml --cov-fail-under=60

test-pipeline:
	pytest $(TESTS)/test_pipeline.py -v --tb=short

test-geometry:
	pytest $(TESTS)/test_geometry.py -v --tb=short

test-causal-bn:
	pytest $(TESTS)/test_causal_bn.py -v --tb=short

# ============================================================
# Training
# ============================================================

train-stage3:
	@echo "Starting Stage 3 Training: IJD Fine-tuning"
	$(PYTHON) $(SCRIPTS)/train_stage3.py \
		--data $(DATA_YAML) \
		--hyp $(HYP_YAML) \
		--weights $(STAGE2_WEIGHTS) \
		--epochs 100 \
		--batch 4 \
		--device 0 \
		--project runs/train \
		--name stage3_ijd

train-stgt:
	@echo "Starting STGT Training (Experimental)"
	$(PYTHON) $(SCRIPTS)/train_stgt.py \
		--data $(VALIDATION)/VISTA_J_FINAL_THESIS_SUMMARY.csv \
		--epochs 50 \
		--batch 16 \
		--lr 1e-3 \
		--device cuda:0 \
		--out-dir runs/train_stgt

# ============================================================
# Inference
# ============================================================

infer:
	@echo "Running full pipeline inference..."
	@if [ ! -f "$(INPUT_VIDEO)" ]; then \
		echo "Error: Input video not found at $(INPUT_VIDEO)"; \
		echo "Place a demo video at $(INPUT_VIDEO) or set INPUT_VIDEO=path/to/video.mp4"; \
		exit 1; \
	fi
	@mkdir -p $(OUTPUTS)
	$(PYTHON) $(SCRIPTS)/infer_video.py \
		--input $(INPUT_VIDEO) \
		--output $(OUTPUT_VIDEO) \
		--weights $(STAGE3_WEIGHTS) \
		--config $(SAHI_YAML) \
		--homography $(HOMOGRAPHY) \
		--device cuda:0

infer-sahi:
	@echo "Running SAHI sliced inference..."
	@if [ ! -f "$(INPUT_VIDEO)" ]; then \
		echo "Error: Input video not found at $(INPUT_VIDEO)"; \
		exit 1; \
	fi
	@mkdir -p $(OUTPUTS)
	$(PYTHON) $(SCRIPTS)/infer_sahi.py \
		--input $(INPUT_VIDEO) \
		--output $(OUTPUTS)/demo_1_sahi.mp4 \
		--weights $(STAGE3_WEIGHTS) \
		--config $(SAHI_YAML) \
		--device cuda:0

# Quick inference with custom video
infer-custom:
	@if [ -z "$(VIDEO)" ]; then \
		echo "Usage: make infer-custom VIDEO=path/to/video.mp4"; \
		exit 1; \
	fi
	@mkdir -p $(OUTPUTS)
	$(PYTHON) $(SCRIPTS)/infer_video.py \
		--input $(VIDEO) \
		--output $(OUTPUTS)/custom_annotated.mp4 \
		--weights $(STAGE3_WEIGHTS) \
		--config $(SAHI_YAML) \
		--homography $(HOMOGRAPHY) \
		--device cuda:0

# ============================================================
# Validation & Docs
# ============================================================

validate:
	@echo "Running validation..."
	$(PYTHON) $(SCRIPTS)/train_stage3.py \
		--data $(DATA_YAML) \
		--hyp $(HYP_YAML) \
		--weights $(STAGE3_WEIGHTS) \
		--epochs 1 \
		--batch 4 \
		--device 0 \
		--project runs/val \
		--name validate \
		--exist-ok
	@echo "Validation complete. Check runs/val/ for metrics."

docs:
	@echo "Generating documentation..."
	@mkdir -p $(DOCS)
	@echo "Documentation sources in $(DOCS)/"
	@echo "Run 'make docs-serve' to preview locally (requires mkdocs)"

docs-serve:
	mkdocs serve -f $(DOCS)/mkdocs.yml

# ============================================================
# Validation Report
# ============================================================

validation-report:
	@echo "Validation report available at: $(VALIDATION)/validation_report.md"
	@cat $(VALIDATION)/validation_report.md | head -50

# ============================================================
# Maintenance
# ============================================================

clean:
	@echo "Cleaning build artifacts..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	find . -name "*.pyo" -delete
	find . -name "*.pyd" -delete
	rm -rf .coverage coverage.xml htmlcov/ .pytest_cache .mypy_cache .ruff_cache
	@echo "Clean complete."

clean-all: clean
	@echo "Cleaning outputs and runs..."
	rm -rf $(OUTPUTS)/*.mp4
	rm -rf runs/
	rm -rf $(VALIDATION)/*.json $(VALIDATION)/*.csv $(VALIDATION)/*.png
	rm -rf $(DOCS)/*.png $(DOCS)/*.tex
	@echo "Deep clean complete."

# ============================================================
# CI/CD Local Simulation
# ============================================================

ci: lint test
	@echo "CI pipeline completed successfully!"

ci-full: lint test-cov
	@echo "Full CI pipeline completed!"

# ============================================================
# Utility Targets
# ============================================================

check-imports:
	@echo "Checking critical imports..."
	$(PYTHON) -c "
from src.pipeline.core import VistaJFrameProcessor, PipelineConfig
from src.detection.model import VISTAJDetector, SAHIInferencer
from src.tracking.bytetrack_wrapper import ByteTrackWrapper
from risk_model.voi import VOICalculator
from risk_model.vttc import compute_ttc, compute_vttc
from risk_model.causal_bn import CausalBN, get_causal_bn
from risk_model.ssm import SSMFeatureExtractor
from risk_model.digital_twin import get_digital_twin
from utils.geometry import px_to_meters
from utils.viz import draw_risk_overlay
from utils.io import create_video_writer
print('✅ All critical imports successful')
"

smoke-test:
	@echo "Running smoke test..."
	$(PYTHON) -c "
import torch
import numpy as np
from src.pipeline.core import VistaJFrameProcessor, PipelineConfig

cfg = PipelineConfig(
    det_conf_thresh=0.25, det_iou_thresh=0.45, det_imgsz=640,
    track_thresh=0.25, track_buffer=30, match_thresh=0.8,
    conflict_radius_m=15.0, fps=30,
    use_causal_bn=True, use_digital_twin=True
)

processor = VistaJFrameProcessor(PipelineConfig(
    det_conf_thresh=0.25, det_iou_thresh=0.45, det_imgsz=640,
    track_thresh=0.25, track_buffer=30, match_thresh=0.8,
    conflict_radius_m=15.0, fps=30, use_causal_bn=True, use_digital_twin=True
))

frame = np.zeros((480, 640, 3), dtype=np.uint8)
result = processor.process_frame(frame)

assert result.frame_idx == 1
assert isinstance(result.tracks, list)
assert isinstance(result.voi_per_lane, dict)
print('✅ Pipeline smoke test passed')
"

# ============================================================
# Environment Info
# ============================================================

env-info:
	@echo "=== Environment Info ==="
	@$(PYTHON) -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
	@$(PYTHON) -c "import ultralytics; print(f'Ultralytics: {ultralytics.__version__}')"
	@$(PYTHON) -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
	@$(PYTHON) -c "import numpy; print(f'NumPy: {numpy.__version__}')"

# ============================================================
# Quick Aliases
# ============================================================

# Short aliases
i: infer
is: infer-sahi
t3: train-stage3
ts: train-stgt
t: test
l: lint
f: format
c: clean
ca: clean-all
d: download-weights
