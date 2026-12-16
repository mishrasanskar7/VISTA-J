"""
VISTA-J YOLOv8 Training Wrapper
Ultralytics training with exact Stage 3 hyperparameters
"""
from pathlib import Path
from typing import Optional
import torch
from ultralytics import YOLO


def train_yolo(
    model: str,
    data: str,
    epochs: int = 100,
    batch: int = 4,
    imgsz: int = 640,
    optimizer: str = "AdamW",
    lr0: float = 5e-4,
    lrf: float = 0.01,
    momentum: float = 0.937,
    weight_decay: float = 5e-4,
    freeze: int = 6,
    cos_lr: bool = True,
    augment: bool = True,
    mosaic: float = 1.0,
    mixup: float = 0.15,
    copy_paste: float = 0.1,
    device: str = "0",
    project: str = "runs/train",
    name: str = "stage3_ijd",
    exist_ok: bool = True,
    patience: int = 50,
    save_period: int = 5,          # Fixed: was -1, hyperparams says 5
    seed: int = 42,
    deterministic: bool = True,
    single_cls: bool = False,
    rect: bool = False,
    workers: int = 0,              # Fixed: was 4, hyperparams says 0 (Windows)
    **kwargs,
):
    """
    Train YOLOv8 with VISTA-J Stage 3 configuration.
    Matches: YOLOv8m, AdamW, lr=5e-4, freeze=6, batch=4, 100 epochs
    """
    # Load model (Stage 2 weights or yolov8m.pt)
    yolo = YOLO(model)
    
    # Train
    results = yolo.train(
        data=data,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        optimizer=optimizer,
        lr0=lr0,
        lrf=lrf,
        momentum=momentum,
        weight_decay=weight_decay,
        freeze=freeze,
        cos_lr=cos_lr,
        augment=augment,
        mosaic=mosaic,
        mixup=mixup,
        copy_paste=copy_paste,
        device=device,              # Fixed: now in signature
        project=project,
        name=name,
        exist_ok=exist_ok,
        patience=patience,
        save_period=save_period,    # Fixed: now 5
        seed=seed,
        deterministic=deterministic,
        single_cls=single_cls,
        rect=rect,
        workers=workers,            # Fixed: now 0
        verbose=True,
        **kwargs,
    )

    print(f"\n[TRAIN] Completed. Best weights: {Path(project) / name / 'weights' / 'best.pt'}")
    print(f"[TRAIN] Last weights:  {Path(project) / name / 'weights' / 'last.pt'}")
    print(f"[TRAIN] Results CSV:   {Path(project) / name / 'results.csv'}")

    return results


def validate_yolo(
    weights: str,
    data: str,
    imgsz: int = 640,
    batch: int = 4,
    device: str = "0",
    split: str = "test",
    **kwargs,
):
    """Validate YOLOv8 model on dataset split."""
    yolo = YOLO(weights)
    metrics = yolo.val(
        data=data,
        imgsz=imgsz,
        batch=batch,
        device=device,
        split=split,
        verbose=True,
        **kwargs,
    )
    return metrics
