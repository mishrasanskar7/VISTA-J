#!/usr/bin/env python3
"""
VISTA-J SAHI Sliced Inference
For 4K / large-frame drone video where objects are small.
Usage: python scripts/infer_sahi.py --input assets/demo_1.mp4 --output outputs/demo_1_sahi.mp4 --weights weights/VISTA-J_Final_Weights.pt --config configs/sahi_inference.yaml
"""
import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
import sys
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.sahi_infer import SAHIInferencer
from tracking.bytetrack_wrapper import ByteTrackWrapper
from risk_model.voi import VOICalculator
from risk_model.causal_bn import CausalBN
from pipeline.core import VistaJFrameProcessor
from utils.viz import draw_risk_overlay
from utils.io import VideoWriter


def parse_args():
    ap = argparse.ArgumentParser(description="VISTA-J SAHI Sliced Inference")
    ap.add_argument("--input", required=True, help="Input video path")
    ap.add_argument("--output", required=True, help="Output annotated video path")
    ap.add_argument("--weights", required=True, help="YOLOv8 weights (.pt)")
    ap.add_argument("--config", default="configs/sahi_inference.yaml", help="SAHI config YAML")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    ap.add_argument("--homography", help="Optional: path to homography matrix .npy")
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

    # SAHI detector (wraps YOLOv8 + slicing)
    detector = SAHIInferencer(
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

    # Tracker
    tracker = ByteTrackWrapper()

    # VOI
    voi_calc = VOICalculator(alpha=0.30, cone_angle_deg=60, cone_depth_m=20.0)

    # Causal BN
    causal_bn = CausalBN(config_path="configs/causal_bn_cpt.yaml")

    # Frame processor
    processor = VistaJFrameProcessor(
        detector=detector,
        tracker=tracker,
        voi_calc=voi_calc,
        causal_bn=causal_bn,
        homography_path=args.homography
    )

    # Video I/O
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = VideoWriter(args.output, fps, (w, h))

    print(f"[INFO] Processing (SAHI): {args.input} ({w}x{h} @ {fps:.1f} FPS)")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        risk_outputs = processor.process(frame)
        vis_frame = draw_risk_overlay(frame, risk_outputs)
        writer.write(vis_frame)

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  Frame {frame_idx}...")

    cap.release()
    writer.release()
    print(f"[DONE] Output saved to: {args.output}")


if __name__ == "__main__":
    main()
