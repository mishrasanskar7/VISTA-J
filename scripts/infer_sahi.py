#!/usr/bin/env python3
"""
VISTA-J SAHI Sliced Inference
For 4K / large-frame drone video where objects are small.

Usage:
    python scripts/infer_sahi.py \
        --input assets/demo_1.mp4 \
        --output outputs/demo_1_sahi.mp4 \
        --weights weights/VISTA-J_Final_Weights.pt \
        --config configs/sahi_inference.yaml \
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

from detection.model import SAHIInferencer
from pipeline.core import VistaJFrameProcessor, PipelineConfig
from utils.viz import draw_risk_overlay
from utils.io import create_video_writer, video_info


def parse_args():
    ap = argparse.ArgumentParser(description="VISTA-J SAHI Sliced Inference")
    ap.add_argument("--input", required=True, help="Input video path")
    ap.add_argument("--output", required=True, help="Output annotated video path")
    ap.add_argument("--weights", required=True, help="YOLOv8 weights (.pt)")
    ap.add_argument("--config", default="configs/sahi_inference.yaml", help="SAHI config YAML")
    ap.add_argument("--homography", help="Optional: path to homography matrix .npy")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    return ap.parse_args()


def load_sahi_config(config_path):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("sahi", {})


def main():
    args = parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Load SAHI config
    sahi_cfg = load_sahi_config(args.config)
    print(f"[INFO] SAHI config: slice={sahi_cfg.get('slice_height')}x{sahi_cfg.get('slice_width')}, "
          f"overlap={sahi_cfg.get('overlap_height_ratio')}")

    # Load homography if provided
    H = None
    if args.homography and Path(args.homography).exists():
        H = np.load(args.homography)
        print(f"[INFO] Loaded homography from {args.homography}")

    # Build PipelineConfig for VistaJFrameProcessor
    # Note: SAHI is used as the detector backend via SAHIInferencer
    pipeline_cfg = PipelineConfig(
        det_conf_thresh=sahi_cfg.get("conf_threshold", 0.25),
        det_iou_thresh=sahi_cfg.get("iou_threshold", 0.5),
        det_imgsz=sahi_cfg.get("slice_height", 640),
        track_thresh=0.25,
        track_buffer=30,
        match_thresh=0.8,
        H_matrix=H,
        fps=30,
        conflict_radius_m=15.0,
        use_causal_bn=True,
        use_digital_twin=True,
    )

    # Create processor with SAHI detector
    # We override the detector to use SAHIInferencer
    processor = VistaJFrameProcessor(pipeline_cfg)
    
    # Replace the internal detector with SAHI-wrapped detector
    processor.detector = SAHIInferencer(
        weights=args.weights,
        device=device,
        slice_height=sahi_cfg.get("slice_height", 640),
        slice_width=sahi_cfg.get("slice_width", 640),
        overlap_height_ratio=sahi_cfg.get("overlap_height_ratio", 0.2),
        overlap_width_ratio=sahi_cfg.get("overlap_width_ratio", 0.2),
        iou_threshold=sahi_cfg.get("iou_threshold", 0.5),
        conf_threshold=sahi_cfg.get("conf_threshold", 0.25),
        postprocess_type=sahi_cfg.get("postprocess_type", "NMS"),
    )

    # Video I/O
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input: {args.input}")

    info = video_info(cap)
    writer = create_video_writer(args.output, cap)

    print(f"[INFO] Processing (SAHI): {args.input} ({info['width']}x{info['height']} @ {info['fps']:.1f} FPS)")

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
            result.H if hasattr(result, 'H') else None,
            info['fps'],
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
