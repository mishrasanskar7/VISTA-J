"""
VISTA-J Spatio-Temporal Graph Transformer (STGT) Risk Model

Architecture from notebook:
- Temporal Encoder: 2-layer LSTM (feat_dim=8, hidden=64, dropout=0.2)
- Spatial FC: Linear(hidden, hidden) — placeholder for GATConv
- Fusion: Linear(hidden*2, hidden) → ReLU → Dropout(0.3) → Linear(hidden, 2)
- Output: 2-class (conflict / no-conflict)
- Total params: 64,770

Input: (batch, seq_len=30, feat_dim=8) from SSMFeatureExtractor.frame_feature_matrix()
Output: (batch, 2) logits for [no_conflict, conflict]
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class STGTConfig:
    """Model hyperparameters (match notebook exactly)."""
    feat_dim: int = 8          # [TTC, vTTC, DRAC, VOI, speed1, speed2, class1, class2]
    hidden: int = 64
    num_layers: int = 2
    num_classes: int = 2       # conflict / no-conflict
    lstm_dropout: float = 0.2
    fusion_dropout: float = 0.3
    seq_len: int = 30          # 30-frame history at 30 FPS = 1 second


class STGTModel(nn.Module):
    """
    Spatio-Temporal Graph Transformer for conflict prediction.
    
    Forward pass:
    1. LSTM encodes temporal sequence per pair → (batch, hidden)
    2. Spatial FC projects temporal features (placeholder for graph attention)
    3. Fusion concatenates temporal + spatial → MLP → 2-class logits
    """
    
    def __init__(self, config: Optional[STGTConfig] = None):
        super().__init__()
        self.config = config or STGTConfig()
        c = self.config
        
        # Temporal encoder: 2-layer LSTM
        self.temporal_enc = nn.LSTM(
            input_size=c.feat_dim,
            hidden_size=c.hidden,
            num_layers=c.num_layers,
            batch_first=True,
            dropout=c.lstm_dropout if c.num_layers > 1 else 0.0,
            bidirectional=False
        )
        
        # Spatial projection (placeholder for GATConv when torch-geometric available)
        self.spatial_fc = nn.Linear(c.hidden, c.hidden)
        
        # Fusion MLP
        self.fusion = nn.Sequential(
            nn.Linear(c.hidden * 2, c.hidden),
            nn.ReLU(),
            nn.Dropout(c.fusion_dropout),
            nn.Linear(c.hidden, c.num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize LSTM and Linear layers."""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
            elif 'weight' in name and 'spatial_fc' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight' in name and 'fusion' in name:
                nn.init.xavier_uniform_(param.data)
    
    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Parameters
        ----------
        sequences : (batch, seq_len, feat_dim) or (batch, num_pairs, seq_len, feat_dim)
            If 4D: flatten batch*pairs, process, reshape back
            
        Returns
        -------
        logits : (batch, num_classes) or (batch, num_pairs, num_classes)
        """
        # Handle 4D input: (batch, num_pairs, seq_len, feat_dim)
        if sequences.dim() == 4:
            batch, num_pairs, seq_len, feat_dim = sequences.shape
            sequences = sequences.view(batch * num_pairs, seq_len, feat_dim)
            reshape_back = True
        else:
            reshape_back = False
        
        # LSTM: output = (batch, seq_len, hidden)
        lstm_out, _ = self.temporal_enc(sequences)
        
        # Take last timestep: (batch, hidden)
        temporal_feats = lstm_out[:, -1, :]
        
        # Spatial projection
        spatial_feats = self.spatial_fc(temporal_feats)
        
        # Fusion
        fused = torch.cat([temporal_feats, spatial_feats], dim=-1)
        logits = self.fusion(fused)
        
        if reshape_back:
            logits = logits.view(batch, num_pairs, self.config.num_classes)
        
        return logits
    
    def predict_proba(self, sequences: torch.Tensor) -> torch.Tensor:
        """Return class probabilities via softmax."""
        logits = self.forward(sequences)
        return torch.softmax(logits, dim=-1)
    
    def predict(self, sequences: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Return binary predictions (0=no_conflict, 1=conflict)."""
        probs = self.predict_proba(sequences)
        return (probs[:, 1] > threshold).long()


class STGTTrainer:
    """Training wrapper with class-weighted loss for imbalanced data."""
    
    def __init__(
        self,
        model: STGTModel,
        device: torch.device,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        class_weights: Optional[Tuple[float, float]] = None
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        
        # Class weights for imbalanced conflict data (conflicts are rare)
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(
                weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
            )
        else:
            self.criterion = nn.CrossEntropyLoss()
    
    def train_step(self, sequences: torch.Tensor, labels: torch.Tensor) -> float:
        """Single training step."""
        self.model.train()
        sequences = sequences.to(self.device)
        labels = labels.to(self.device)
        
        self.optimizer.zero_grad()
        logits = self.model(sequences)
        loss = self.criterion(logits, labels)
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    @torch.no_grad()
    def evaluate(self, sequences: torch.Tensor, labels: torch.Tensor) -> dict:
        """Evaluation metrics."""
        self.model.eval()
        sequences = sequences.to(self.device)
        labels = labels.to(self.device)
        
        logits = self.model(sequences)
        loss = self.criterion(logits, labels).item()
        
        preds = logits.argmax(dim=-1)
        acc = (preds == labels).float().mean().item()
        
        # Conflict class (1) metrics
        tp = ((preds == 1) & (labels == 1)).sum().item()
        fp = ((preds == 1) & (labels == 0)).sum().item()
        fn = ((preds == 0) & (labels == 1)).sum().item()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "loss": loss,
            "accuracy": acc,
            "precision_conflict": precision,
            "recall_conflict": recall,
            "f1_conflict": f1
        }
    
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.model.config,
        }, path)
    
    @classmethod
    def load(cls, path: str, device: torch.device) -> 'STGTTrainer':
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=device)
        model = STGTModel(checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        trainer = cls(model, device)
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return trainer


# Example usage & architecture verification
if __name__ == "__main__":
    print("Initializing STGTModel...")
    model = STGTModel()
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Verify matches notebook: 64,770
    assert total_params == 64770, f"Expected 64,770 params, got {total_params}"
    print("✅ Parameter count matches notebook (64,770)")
    
    # Test forward pass
    batch_size = 4
    seq_len = 30
    feat_dim = 8
    
    dummy_input = torch.randn(batch_size, seq_len, feat_dim)
    logits = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {logits.shape}")  # Should be [4, 2]
    
    # Test 4D input (batch, pairs, seq, feat)
    dummy_4d = torch.randn(2, 5, seq_len, feat_dim)  # 2 batches, 5 pairs each
    logits_4d = model(dummy_4d)
    print(f"4D input shape: {dummy_4d.shape}")
    print(f"4D output shape: {logits_4d.shape}")  # Should be [2, 5, 2]
    
    # Test probabilities
    probs = model.predict_proba(dummy_input)
    print(f"Probabilities sum: {probs.sum(dim=-1)}")  # Should be all 1.0
    
    print("\n✅ STGTModel architecture verified")
