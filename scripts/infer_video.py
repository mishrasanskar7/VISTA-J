#!/usr/bin/env python3
"""
VISTA-J Full Pipeline Inference
Detection → Tracking → Homography → VOI → vTTC/SSM → Causal BN → Risk Output

Usage:
    python scripts/infer_video.py \
        --input assets/vista_j_final_planning_report.mp4 \
        --output outputs/vista_j_final_planning_report_annotated.mp4 \
        --weights weights/VISTA_J_FINAL.pt \
        --config configs/hyperparams_stage3_ijd.yaml \
        --homography configs/homography.npy
"""

import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
import sys
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.model import VISTAJDetector
from pipeline.core import VistaJFrameProcessor, PipelineConfig
from utils.viz import draw_risk_overlay
from utils.io import create_video_writer, video_info


def parse_args():
    ap = argparse.ArgumentParser(description="VISTA-J Full Pipeline Inference")
    ap.add_argument("--input", required=True, help="Input video path")
    ap.add_argument("--output", required=True, help="Output annotated video path")
    ap.add_argument("--weights", required=True, help="YOLOv8 weights (.pt)")
    ap.add_argument(
        "--config",
        default="configs/hyperparams_stage3_ijd.yaml",
        help="Pipeline config YAML",
    )
    ap.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    ap.add_argument(
        "--conf", type=float, default=0.25, help="Detection confidence threshold"
    )
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    ap.add_argument(
        "--homography", help="Optional: path to homography matrix .npy (4 corners)"
    )
    return ap.parse_args()


def load_pipeline_config(config_path, args):
    """Load pipeline config from YAML and merge with CLI args."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Override with CLI args
    cfg = {
        "det_conf_thresh": args.conf,
        "det_iou_thresh": args.iou,
        "det_imgsz": cfg.get("imgsz", 640),
        "track_thresh": cfg.get("track_thresh", 0.25),
        "track_buffer": cfg.get("track_buffer", 30),
        "match_thresh": cfg.get("match_thresh", 0.8),
        "fps": cfg.get("fps", 30),
        "conflict_radius_m": cfg.get("conflict_radius_m", 15.0),
        "use_causal_bn": cfg.get("use_causal_bn", True),
        "use_digital_twin": cfg.get("use_digital_twin", True),
    }
    return cfg


def main():
    args = parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Load pipeline config
    pipeline_cfg_dict = load_pipeline_config(args.config, args)

    # Load homography if provided
    H = None
    if args.homography and Path(args.homography).exists():
        H = np.load(args.homography)
        print(f"[INFO] Loaded homography from {args.homography}")
    pipeline_cfg_dict["H_matrix"] = H

    # Create PipelineConfig dataclass
    pipeline_cfg = PipelineConfig(**pipeline_cfg_dict)

    # Create processor (self-contained: creates detector, tracker, VOI, CBN, etc. internally)
    processor = VistaJFrameProcessor(pipeline_cfg)

    # Override detector with specified weights
    processor.detector = VISTAJDetector(
        weights=args.weights,
        device=device,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=pipeline_cfg_dict["det_imgsz"],
    )

    # Video I/O
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input: {args.input}")

    info = video_info(cap)
    writer = create_video_writer(args.output, cap)

    print(
        f"[INFO] Processing: {args.input} ({info['width']}x{info['height']} @ {info['fps']:.1f} FPS)"
    )

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Process frame through full pipeline
        result = processor.process_frame(frame)

        # Draw overlay using FrameResult fields (matches viz.py signature)
        vis_frame = draw_risk_overlay(
            frame,
            result.tracks_world,
            result.voi_per_lane,
            result.conflict_pairs,
            result.pair_ssm,
            result.conflict_probs,
            result.twin_forecasts,
            result.H if hasattr(result, "H") else None,
            info["fps"],
            frame_idx=result.frame_idx,
        )

        writer.write(vis_frame)

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  Frame {frame_idx}...")

    cap.release()
    writer.release()
    print(f"[DONE] Output saved to: {args.output}")


if __name__ == "__main__":
    main()
