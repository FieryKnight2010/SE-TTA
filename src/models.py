"""
Neural network models for drug-disease association prediction.

Models:
1. BaselineMLP: Simple MLP baseline
2. MultimodalDDA: Multimodal fusion model
3. GraphTransformerDDA: Graph Transformer with cross-attention (proposed)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class BaselineMLP(nn.Module):
    """
    Simple MLP baseline for drug-disease association prediction.

    Takes concatenated drug and disease features as input.
    """

    def __init__(
        self,
        drug_dim: int,
        disease_dim: int,
        hidden_dims: list = [512, 256, 128],
        dropout: float = 0.3
    ):
        super().__init__()

        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.disease_encoder = nn.Sequential(
            nn.Linear(disease_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Build classifier layers
        layers = []
        input_dim = 512  # 256 + 256
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, 1))
        self.classifier = nn.Sequential(*layers)

    def forward(
        self,
        drug_features: torch.Tensor,
        disease_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            drug_features: (batch_size, drug_dim)
            disease_features: (batch_size, disease_dim)

        Returns:
            predictions: (batch_size, 1)
        """
        drug_emb = self.drug_encoder(drug_features)
        disease_emb = self.disease_encoder(disease_features)

        combined = torch.cat([drug_emb, disease_emb], dim=1)
        logits = self.classifier(combined)

        return logits


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention layer."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size = query.size(0)

        # Linear projections
        Q = self.w_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        return self.w_o(context)


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention module for fusing drug and disease representations.

    Allows drug features to attend to disease features and vice versa.
    """

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()

        self.drug_to_disease = MultiHeadAttention(d_model, n_heads, dropout)
        self.disease_to_drug = MultiHeadAttention(d_model, n_heads, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        drug_emb: torch.Tensor,
        disease_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            drug_emb: (batch_size, d_model)
            disease_emb: (batch_size, d_model)

        Returns:
            Tuple of updated (drug_emb, disease_emb)
        """
        # Add sequence dimension for attention
        drug_emb = drug_emb.unsqueeze(1)
        disease_emb = disease_emb.unsqueeze(1)

        # Cross-attention
        drug_attended = self.drug_to_disease(drug_emb, disease_emb, disease_emb)
        disease_attended = self.disease_to_drug(disease_emb, drug_emb, drug_emb)

        # Residual + norm
        drug_emb = self.norm1(drug_emb + drug_attended)
        disease_emb = self.norm2(disease_emb + disease_attended)

        # FFN
        drug_emb = self.norm3(drug_emb + self.ffn(drug_emb))
        disease_emb = self.norm3(disease_emb + self.ffn(disease_emb))

        return drug_emb.squeeze(1), disease_emb.squeeze(1)


class MultimodalEncoder(nn.Module):
    """
    Multimodal encoder for drug features.

    Encodes multiple modalities (structure, gene expression, etc.)
    and fuses them using attention.
    """

    def __init__(
        self,
        struct_dim: int,
        expr_dim: int = 978,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()

        # Structure encoder
        self.struct_encoder = nn.Sequential(
            nn.Linear(struct_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Gene expression encoder
        self.expr_encoder = nn.Sequential(
            nn.Linear(expr_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Fusion attention
        self.fusion_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        struct_features: torch.Tensor,
        expr_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            struct_features: (batch_size, struct_dim)
            expr_features: (batch_size, expr_dim) or None

        Returns:
            fused_emb: (batch_size, d_model)
        """
        struct_emb = self.struct_encoder(struct_features)

        if expr_features is not None:
            expr_emb = self.expr_encoder(expr_features)

            # Stack modalities for attention
            modalities = torch.stack([struct_emb, expr_emb], dim=1)  # (B, 2, D)

            # Self-attention across modalities
            fused = self.fusion_attn(modalities, modalities, modalities)
            fused = self.norm(fused + modalities)

            # Pool to single vector
            return fused.mean(dim=1)
        else:
            return struct_emb


class GraphTransformerDDA(nn.Module):
    """
    Graph Transformer for Drug-Disease Association prediction.

    Novel architecture combining:
    1. Multimodal drug encoding (structure + gene expression)
    2. Disease similarity encoding
    3. Cross-attention fusion
    4. Uncertainty estimation via MC dropout
    """

    def __init__(
        self,
        drug_struct_dim: int = 1776,
        drug_expr_dim: int = 978,
        disease_sim_dim: int = 598,
        d_model: int = 256,
        n_heads: int = 8,
        n_cross_layers: int = 2,
        dropout: float = 0.2
    ):
        super().__init__()

        # Drug multimodal encoder
        self.drug_encoder = MultimodalEncoder(
            struct_dim=drug_struct_dim,
            expr_dim=drug_expr_dim,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout
        )

        # Disease encoder (from similarity matrix row)
        self.disease_encoder = nn.Sequential(
            nn.Linear(disease_sim_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Cross-attention layers
        self.cross_attention_layers = nn.ModuleList([
            CrossAttentionFusion(d_model, n_heads, dropout)
            for _ in range(n_cross_layers)
        ])

        # Prediction head
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(
        self,
        drug_struct: torch.Tensor,
        disease_sim: torch.Tensor,
        drug_expr: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            drug_struct: (batch_size, drug_struct_dim) - drug structural features
            disease_sim: (batch_size, disease_sim_dim) - disease similarity row
            drug_expr: (batch_size, drug_expr_dim) - gene expression (optional)

        Returns:
            logits: (batch_size, 1)
        """
        # Encode drug and disease
        drug_emb = self.drug_encoder(drug_struct, drug_expr)
        disease_emb = self.disease_encoder(disease_sim)

        # Cross-attention fusion
        for cross_attn in self.cross_attention_layers:
            drug_emb, disease_emb = cross_attn(drug_emb, disease_emb)

        # Concatenate and predict
        combined = torch.cat([drug_emb, disease_emb], dim=1)
        logits = self.classifier(combined)

        return logits

    def predict_with_uncertainty(
        self,
        drug_struct: torch.Tensor,
        disease_sim: torch.Tensor,
        drug_expr: Optional[torch.Tensor] = None,
        n_samples: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict with uncertainty estimation using MC dropout.

        Returns:
            Tuple of (mean_prediction, uncertainty)
        """
        self.train()  # Enable dropout

        predictions = []
        for _ in range(n_samples):
            with torch.no_grad():
                pred = torch.sigmoid(self(drug_struct, disease_sim, drug_expr))
                predictions.append(pred)

        predictions = torch.stack(predictions, dim=0)
        mean_pred = predictions.mean(dim=0)
        uncertainty = predictions.std(dim=0)

        return mean_pred, uncertainty


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


if __name__ == "__main__":
    # Test models
    print("Testing models...")

    batch_size = 32
    drug_struct_dim = 1776
    drug_expr_dim = 978
    disease_sim_dim = 598

    # Create dummy data
    drug_struct = torch.randn(batch_size, drug_struct_dim)
    drug_expr = torch.randn(batch_size, drug_expr_dim)
    disease_sim = torch.randn(batch_size, disease_sim_dim)

    # Test BaselineMLP
    print("\n1. BaselineMLP")
    baseline = BaselineMLP(drug_struct_dim, disease_sim_dim)
    out = baseline(drug_struct, disease_sim)
    print(f"   Output shape: {out.shape}")
    print(f"   Parameters: {sum(p.numel() for p in baseline.parameters()):,}")

    # Test GraphTransformerDDA
    print("\n2. GraphTransformerDDA")
    model = GraphTransformerDDA(
        drug_struct_dim=drug_struct_dim,
        drug_expr_dim=drug_expr_dim,
        disease_sim_dim=disease_sim_dim
    )
    out = model(drug_struct, disease_sim, drug_expr)
    print(f"   Output shape: {out.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test uncertainty estimation
    print("\n3. Uncertainty Estimation")
    mean_pred, uncertainty = model.predict_with_uncertainty(
        drug_struct, disease_sim, drug_expr, n_samples=5
    )
    print(f"   Mean prediction shape: {mean_pred.shape}")
    print(f"   Uncertainty shape: {uncertainty.shape}")
    print(f"   Mean uncertainty: {uncertainty.mean().item():.4f}")
