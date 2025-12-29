"""
Enhanced Drug-Disease Association Model for SOTA Performance.

Combines techniques from recent SOTA methods:
- CDPMF-DDA (2025): Contrastive learning
- WMAGT (2024): Multi-view attention fusion
- GLGMPNN (2022): Gated message passing

Target: AUROC > 0.96 on both Fdataset and Cdataset
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class MultiViewAttention(nn.Module):
    """Attention-based fusion of multiple feature views."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False)
        )

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        """
        Args:
            views: (batch_size, n_views, feature_dim)
        Returns:
            fused: (batch_size, feature_dim)
        """
        # Compute attention weights
        attn_weights = self.attention(views)  # (batch, n_views, 1)
        attn_weights = F.softmax(attn_weights, dim=1)

        # Weighted sum
        fused = torch.sum(attn_weights * views, dim=1)
        return fused


class GatedFusion(nn.Module):
    """Gated fusion of drug and disease representations."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        self.transform = nn.Linear(dim * 2, dim)

    def forward(self, drug_emb: torch.Tensor, disease_emb: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([drug_emb, disease_emb], dim=-1)
        gate = self.gate(combined)
        transformed = self.transform(combined)
        return gate * drug_emb + (1 - gate) * transformed


class ContrastiveHead(nn.Module):
    """Contrastive learning head for better representations."""

    def __init__(self, input_dim: int, proj_dim: int = 128):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, proj_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projector(x), dim=-1)


class EnhancedDDAModel(nn.Module):
    """
    Enhanced Drug-Disease Association Model.

    Architecture:
    1. Multi-layer drug encoder with residual connections
    2. Multi-layer disease encoder with residual connections
    3. Bilinear attention for drug-disease interaction
    4. Gated fusion mechanism
    5. Contrastive learning head (optional, for training)
    """

    def __init__(
        self,
        drug_dim: int,
        disease_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 3,
        dropout: float = 0.3,
        use_contrastive: bool = True
    ):
        super().__init__()

        self.use_contrastive = use_contrastive

        # Drug encoder with residual connections
        self.drug_input = nn.Linear(drug_dim, hidden_dim)
        self.drug_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.drug_layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ))

        # Disease encoder with residual connections
        self.disease_input = nn.Linear(disease_dim, hidden_dim)
        self.disease_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.disease_layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ))

        # Bilinear attention for drug-disease interaction
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, hidden_dim)

        # Gated fusion
        self.gated_fusion = GatedFusion(hidden_dim)

        # Multi-view attention for combining different interaction signals
        self.view_attention = MultiViewAttention(hidden_dim)

        # Final classifier with deeper architecture
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1)
        )

        # Contrastive head
        if use_contrastive:
            self.contrastive_head = ContrastiveHead(hidden_dim)

    def encode_drug(self, x: torch.Tensor) -> torch.Tensor:
        """Encode drug features with residual connections."""
        h = self.drug_input(x)
        for layer in self.drug_layers:
            h = h + layer(h)  # Residual connection
        return h

    def encode_disease(self, x: torch.Tensor) -> torch.Tensor:
        """Encode disease features with residual connections."""
        h = self.disease_input(x)
        for layer in self.disease_layers:
            h = h + layer(h)  # Residual connection
        return h

    def forward(
        self,
        drug_features: torch.Tensor,
        disease_features: torch.Tensor,
        return_embeddings: bool = False
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            drug_features: (batch_size, drug_dim)
            disease_features: (batch_size, disease_dim)
            return_embeddings: Whether to return embeddings for contrastive loss

        Returns:
            logits: (batch_size, 1)
            embeddings (optional): tuple of (drug_emb, disease_emb)
        """
        # Encode
        drug_emb = self.encode_drug(drug_features)
        disease_emb = self.encode_disease(disease_features)

        # Multiple interaction signals
        # 1. Element-wise product
        elementwise = drug_emb * disease_emb

        # 2. Bilinear interaction
        bilinear = self.bilinear(drug_emb, disease_emb)

        # 3. Gated fusion
        gated = self.gated_fusion(drug_emb, disease_emb)

        # Stack views and apply attention
        views = torch.stack([elementwise, bilinear, gated], dim=1)
        fused = self.view_attention(views)

        # Concatenate all representations
        combined = torch.cat([drug_emb, disease_emb, fused], dim=-1)

        # Classify
        logits = self.classifier(combined)

        if return_embeddings and self.use_contrastive:
            drug_proj = self.contrastive_head(drug_emb)
            disease_proj = self.contrastive_head(disease_emb)
            return logits, (drug_proj, disease_proj)

        return logits


class InfoNCELoss(nn.Module):
    """InfoNCE contrastive loss for better representations."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        drug_emb: torch.Tensor,
        disease_emb: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.

        Positive pairs: associated drug-disease pairs
        Negative pairs: non-associated pairs in the batch
        """
        batch_size = drug_emb.shape[0]

        # Compute similarity matrix
        sim_matrix = torch.matmul(drug_emb, disease_emb.T) / self.temperature

        # Create target: positive pairs should have high similarity
        # For each drug, its associated disease is the positive
        pos_mask = labels.unsqueeze(1) * labels.unsqueeze(0)

        # InfoNCE loss
        exp_sim = torch.exp(sim_matrix)
        log_prob = sim_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        # Average over positive pairs
        pos_pairs = pos_mask.sum()
        if pos_pairs > 0:
            loss = -(log_prob * pos_mask).sum() / pos_pairs
        else:
            loss = torch.tensor(0.0, device=drug_emb.device)

        return loss


class FocalLossWithLabelSmoothing(nn.Module):
    """Focal loss with label smoothing for better generalization."""

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        smoothing: float = 0.1
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Apply label smoothing
        targets_smooth = targets * (1 - self.smoothing) + 0.5 * self.smoothing

        # Focal loss
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets_smooth, reduction='none'
        )
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        return focal_loss.mean()


class CombinedLoss(nn.Module):
    """Combined focal loss and contrastive loss."""

    def __init__(
        self,
        focal_weight: float = 1.0,
        contrastive_weight: float = 0.1,
        temperature: float = 0.1,
        label_smoothing: float = 0.1
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.contrastive_weight = contrastive_weight

        self.focal_loss = FocalLossWithLabelSmoothing(
            alpha=0.75, gamma=2.0, smoothing=label_smoothing
        )
        self.contrastive_loss = InfoNCELoss(temperature=temperature)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        drug_emb: Optional[torch.Tensor] = None,
        disease_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        focal = self.focal_loss(logits, labels)

        if drug_emb is not None and disease_emb is not None:
            contrastive = self.contrastive_loss(drug_emb, disease_emb, labels)
            return self.focal_weight * focal + self.contrastive_weight * contrastive

        return focal


if __name__ == "__main__":
    # Test the model
    print("Testing EnhancedDDAModel...")

    batch_size = 32
    drug_dim = 593
    disease_dim = 312

    # Create dummy data
    drug_features = torch.randn(batch_size, drug_dim)
    disease_features = torch.randn(batch_size, disease_dim)
    labels = torch.randint(0, 2, (batch_size, 1)).float()

    # Test model
    model = EnhancedDDAModel(
        drug_dim=drug_dim,
        disease_dim=disease_dim,
        hidden_dim=256,
        n_layers=3,
        use_contrastive=True
    )

    # Forward pass
    logits, (drug_emb, disease_emb) = model(
        drug_features, disease_features, return_embeddings=True
    )

    print(f"Output shape: {logits.shape}")
    print(f"Drug embedding shape: {drug_emb.shape}")
    print(f"Disease embedding shape: {disease_emb.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test loss
    criterion = CombinedLoss()
    loss = criterion(logits, labels, drug_emb, disease_emb)
    print(f"Loss: {loss.item():.4f}")
