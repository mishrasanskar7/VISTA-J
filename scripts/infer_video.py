#!/usr/bin/env python3
"""
VISTA-J Full Pipeline Inference
Detection → Tracking → Homography → VOI → vTTC/SSM → Causal BN → Risk Output
Usage: python scripts/infer_video.py --input assets/demo_1.mp4 --output outputs/demo_1_annotated.mp4 --weights weights/VISTA-J_Final_Weights.pt --config configs/sahi_inference.yaml
"""
import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.model import VISTAJDetector
from tracking.bytetrack_wrapper import ByteTrackWrapper
from risk_model.voi import VOICalculator
from risk_model.vttc import compute_vttc, compute_ttc, compute_pet, compute_drac
from risk_model.causal_bn import CausalBN
from risk_model.ssm import compute_ssm_features
from pipeline.core import VistaJFrameProcessor
from utils.viz import draw_risk_overlay
from utils.io import VideoWriter


def parse_args():
    ap = argparse.ArgumentParser(description="VISTA-J Full Pipeline Inference")
    ap.add_argument("--input", required=True, help="Input video path")
    ap.add_argument("--output", required=True, help="Output annotated video path")
    ap.add_argument("--weights", required=True, help="YOLOv8 weights (.pt)")
    ap.add_argument("--config", default="configs/sahi_inference.yaml", help="SAHI config (optional)")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    ap.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    ap.add_argument("--homography", help="Optional: path to homography matrix .npy (4 corners)")
    return ap.parse_args()


def main():
    args = parse_args()

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Load detector
    detector = VISTAJDetector(
        weights=args.weights,
        device=device,
        conf_thres=args.conf,
        iou_thres=args.iou
    )

    # Load tracker (ByteTrack via Ultralytics)
    tracker = ByteTrackWrapper()

    # VOI calculator (geometric visibility cone)
    voi_calc = VOICalculator(
        alpha=0.30,
        cone_angle_deg=60,
        cone_depth_m=20.0
    )

    # Causal BN
    causal_bn = CausalBN(config_path="configs/causal_bn_cpt.yaml")

    # Frame processor (integrates everything)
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

    print(f"[INFO] Processing: {args.input} ({w}x{h} @ {fps:.1f} FPS)")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Full pipeline: detect → track → homography → VOI → SSM → CBN → risk
        risk_outputs = processor.process(frame)

        # Visualize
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
