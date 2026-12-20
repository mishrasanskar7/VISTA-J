#!/usr/bin/env python3
"""
VISTA-J Stage 3 Training: IJD Fine-tuning
Usage: python scripts/train_stage3.py --data configs/data_ijd.yaml --hyp configs/hyperparams_stage3_ijd.yaml --weights weights/stage2_jatayu_best_FINAL.pt --epochs 100 --batch 4 --device 0
"""

import argparse
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.train import train_yolo


def parse_args():
    ap = argparse.ArgumentParser(description="VISTA-J Stage 3: IJD Fine-tuning")
    ap.add_argument(
        "--data", required=True, help="Dataset config YAML (configs/data_ijd.yaml)"
    )
    ap.add_argument(
        "--hyp",
        required=True,
        help="Hyperparameters YAML (configs/hyperparams_stage3_ijd.yaml)",
    )
    ap.add_argument(
        "--weights", required=True, help="Stage 2 weights (stage2_jatayu_best_FINAL.pt)"
    )
    ap.add_argument("--epochs", type=int, default=100, help="Epochs (default: 100)")
    ap.add_argument("--batch", type=int, default=4, help="Batch size (default: 4)")
    ap.add_argument("--device", default="0", help="CUDA device (default: 0)")
    ap.add_argument("--project", default="runs/train", help="Save directory")
    ap.add_argument("--name", default="stage3_ijd", help="Run name")
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader workers (default: 0 for Windows)",
    )
    return ap.parse_args()


def load_hyp(hyp_path):
    with open(hyp_path, "r") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    hyp = load_hyp(args.hyp)

    print("=" * 60)
    print("VISTA-J Stage 3: IJD Fine-tuning")
    print("=" * 60)
    print(f"Data config:    {args.data}")
    print(f"Hyperparams:    {args.hyp}")
    print(f"Init weights:   {args.weights}")
    print(f"Epochs:         {args.epochs}")
    print(f"Batch size:     {args.batch}")
    print(f"Device:         {args.device}")
    print(f"Workers:        {args.workers}")
    print(f"Freeze layers:  {hyp.get('freeze', 6)}")
    print(f"Optimizer:      {hyp.get('optimizer', 'AdamW')}")
    print(f"LR:             {hyp.get('lr0', 5e-4)}")
    print("=" * 60)

    # Train
    train_yolo(
        model=args.weights,
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=hyp.get("imgsz", 640),
        optimizer=hyp.get("optimizer", "AdamW"),
        lr0=hyp.get("lr0", 5e-4),
        lrf=hyp.get("lrf", 0.01),
        momentum=hyp.get("momentum", 0.937),
        weight_decay=hyp.get("weight_decay", 5e-4),
        freeze=hyp.get("freeze", 6),
        cos_lr=hyp.get("cos_lr", True),
        augment=hyp.get("augment", True),
        mosaic=hyp.get("mosaic", 1.0),
        mixup=hyp.get("mixup", 0.15),
        copy_paste=hyp.get("copy_paste", 0.1),
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=hyp.get("patience", 50),
        save_period=hyp.get("save_period", 5),
        seed=hyp.get("seed", 42),
        deterministic=hyp.get("deterministic", True),
        single_cls=hyp.get("single_cls", False),
        rect=hyp.get("rect", False),
        workers=args.workers,  # Use CLI arg (default 0 for Windows)
        verbose=True,
    )

    print("\n[DONE] Training complete. Best weights at:")
    print(f"  {args.project}/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
