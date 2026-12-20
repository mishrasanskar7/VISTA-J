#!/usr/bin/env python3
"""
VISTA-J STGT Risk Model Training (EXPERIMENTAL — not in paper)
Spatio-Temporal Graph Transformer (LSTM + Spatial FC) for conflict risk prediction

Usage:
    python scripts/train_stgt.py \
        --data validation/VISTA_J_FINAL_THESIS_SUMMARY.csv \
        --epochs 50 --batch 16 --lr 1e-3 --device cuda:0 \
        --out-dir runs/train_stgt
"""

import argparse
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risk_model.stgt import STGTModel, STGTConfig, STGTTrainer


class STGTDataset(torch.utils.data.Dataset):
    """Dataset: sequences of 8-dim conflict features over 30 timesteps → 2-class risk"""

    def __init__(self, csv_path, seq_len=30, feat_dim=8):
        df = pd.read_csv(csv_path)
        # Expected columns: track_id, frame, feat_0...feat_7, risk_label (0/1)
        self.sequences = []
        self.labels = []

        for track_id, group in df.groupby("track_id"):
            group = group.sort_values("frame")
            feat_cols = [f"feat_{i}" for i in range(feat_dim)]
            if not all(c in group.columns for c in feat_cols):
                raise ValueError(f"Missing feature columns {feat_cols} in CSV")

            feats = group[feat_cols].values  # (T, 8)
            label = group["risk_label"].iloc[-1]  # last frame label

            # Pad or truncate to seq_len
            if len(feats) >= seq_len:
                feats = feats[-seq_len:]
            else:
                pad = np.zeros((seq_len - len(feats), feat_dim))
                feats = np.vstack([pad, feats])

            self.sequences.append(feats)
            self.labels.append(label)

        self.sequences = torch.tensor(np.array(self.sequences), dtype=torch.float32)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.long)
        print(
            f"[DATA] Loaded {len(self.sequences)} sequences, shape: {self.sequences.shape}"
        )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def parse_args():
    ap = argparse.ArgumentParser(description="VISTA-J STGT Training (EXPERIMENTAL)")
    ap.add_argument(
        "--data", required=True, help="CSV with conflict features + risk labels"
    )
    ap.add_argument("--epochs", type=int, default=50, help="Epochs (default: 50)")
    ap.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    ap.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)"
    )
    ap.add_argument("--device", default="cuda:0", help="Device (default: cuda:0)")
    ap.add_argument(
        "--seq-len", type=int, default=30, help="Sequence length (default: 30)"
    )
    ap.add_argument("--feat-dim", type=int, default=8, help="Feature dim (default: 8)")
    ap.add_argument(
        "--hidden", type=int, default=64, help="LSTM hidden size (default: 64)"
    )
    ap.add_argument(
        "--num-layers", type=int, default=2, help="LSTM layers (default: 2)"
    )
    ap.add_argument("--out-dir", default="runs/train_stgt", help="Output directory")
    ap.add_argument(
        "--class-weight-0", type=float, default=1.0, help="Weight for no-conflict class"
    )
    ap.add_argument(
        "--class-weight-1", type=float, default=5.0, help="Weight for conflict class"
    )
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Dataset
    dataset = STGTDataset(args.data, seq_len=args.seq_len, feat_dim=args.feat_dim)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, shuffle=True)

    # Model config (matches notebook: 2-layer LSTM, 64 hidden, 8 feat → 2 classes, 64,770 params)
    config = STGTConfig(
        feat_dim=args.feat_dim,
        hidden=args.hidden,
        num_layers=args.num_layers,
        num_classes=2,
        seq_len=args.seq_len,
    )
    model = STGTModel(config).to(device)
    print(f"[INFO] Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Trainer (handles class-weighted loss, AdamW, cosine annealing)
    trainer = STGTTrainer(
        model=model,
        device=device,
        lr=args.lr,
        weight_decay=1e-4,
        class_weights=(args.class_weight_0, args.class_weight_1)
        if args.class_weight_1 > 0
        else None,
    )

    # Training loop using STGTTrainer
    best_acc = 0.0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for seq, label in loader:
            seq, label = seq.to(device), label.to(device)
            loss = trainer.train_step(seq, label)
            total_loss += loss

            # Track accuracy
            with torch.no_grad():
                logits = model(seq.to(device))
                pred = logits.argmax(dim=1)
                correct += (pred == label.to(device)).sum().item()
                total += seq.size(0)

        acc = 100.0 * correct / total
        avg_loss = total_loss / len(loader)
        print(
            f"Epoch {epoch:3d}/{args.epochs} | Loss: {avg_loss:.4f} | Acc: {acc:.1f}%"
        )

        # Save best model
        if acc > best_acc:
            best_acc = acc
            trainer.save(out_dir / "stgt_best.pt")
            print(f"  → New best model saved (Acc: {best_acc:.1f}%)")

    print(f"\n[DONE] Best accuracy: {best_acc:.1f}%")
    print(f"Best model saved to: {args.out_dir}/stgt_best.pt")


if __name__ == "__main__":
    main()
