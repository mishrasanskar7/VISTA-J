#!/usr/bin/env python3
"""
VISTA-J STGT Risk Model Training
Spatio-Temporal Graph Transformer (LSTM + Spatial FC) for conflict risk prediction
Usage: python scripts/train_stgt.py --data validation/VISTA_J_FINAL_THESIS_SUMMARY.csv --config configs/digital_twin_sim.yaml
"""
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risk_model.stgt import STGTModel


class STGTDataset(torch.utils.data.Dataset):
    """Dataset: sequences of 8-dim conflict features over 30 timesteps → 2-class risk"""
    def __init__(self, csv_path, seq_len=30, feat_dim=8):
        df = pd.read_csv(csv_path)
        # Expected columns: track_id, frame, feat_0...feat_7, risk_label (0/1)
        # Group by track_id to form sequences
        self.sequences = []
        self.labels = []
        
        for track_id, group in df.groupby("track_id"):
            group = group.sort_values("frame")
            feats = group[[f"feat_{i}" for i in range(feat_dim)]].values  # (T, 8)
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
        print(f"[DATA] Loaded {len(self.sequences)} sequences, shape: {self.sequences.shape}")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def parse_args():
    ap = argparse.ArgumentParser(description="VISTA-J STGT Training")
    ap.add_argument("--data", required=True, help="CSV with conflict features + risk labels")
    ap.add_argument("--config", default="configs/digital_twin_sim.yaml", help="Config YAML (optional)")
    ap.add_argument("--epochs", type=int, default=50, help="Epochs (default: 50)")
    ap.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    ap.add_argument("--device", default="cuda:0", help="Device (default: cuda:0)")
    ap.add_argument("--seq-len", type=int, default=30, help="Sequence length (default: 30)")
    ap.add_argument("--feat-dim", type=int, default=8, help="Feature dim (default: 8)")
    ap.add_argument("--hidden", type=int, default=64, help="LSTM hidden size (default: 64)")
    ap.add_argument("--out-dir", default="runs/train_stgt", help="Output directory")
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Dataset
    dataset = STGTDataset(args.data, seq_len=args.seq_len, feat_dim=args.feat_dim)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, shuffle=True)

    # Model (from notebook: 2-layer LSTM, 64 hidden, 8 feat → 2 classes, 64,770 params)
    model = STGTModel(feat_dim=args.feat_dim, hidden=args.hidden, num_classes=2).to(device)
    print(f"[INFO] Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Loss & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        correct = 0
        total = 0
        
        for seq, label in loader:
            seq, label = seq.to(device), label.to(device)
            
            optimizer.zero_grad()
            logits = model(seq)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * seq.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == label).sum().item()
            total += seq.size(0)
        
        scheduler.step()
        acc = 100.0 * correct / total
        avg_loss = total_loss / total
        print(f"Epoch {epoch:3d}/{args.epochs} | Loss: {avg_loss:.4f} | Acc: {acc:.1f}% | LR: {scheduler.get_last_lr()[0]:.2e}")

    # Save
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "stgt_best.pt")
    print(f"\n[DONE] Model saved to: {out_dir}/stgt_best.pt")


if __name__ == "__main__":
    main()
