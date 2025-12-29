"""
Improved neural network models for drug-disease association prediction.

Improvements over baseline:
1. Feature interactions (bilinear + element-wise product)
2. Residual connections
3. Layer normalization option
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImprovedMLP(nn.Module):
    """
    Improved MLP with feature interactions for drug-disease association prediction.

    Key improvements:
    - Bilinear and element-wise feature interactions
    - Residual connections in classifier
    - Flexible normalization (BatchNorm or LayerNorm)
    """

    def __init__(
        self,
        drug_dim: int,
        disease_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        use_layer_norm: bool = False
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        norm_layer = nn.LayerNorm if use_layer_norm else nn.BatchNorm1d

        # Drug encoder
        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim),
            norm_layer(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Disease encoder
        self.disease_encoder = nn.Sequential(
            nn.Linear(disease_dim, hidden_dim),
            norm_layer(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Bilinear interaction layer
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, hidden_dim)

        # Combined input: drug(256) + disease(256) + bilinear(256) + element-wise(256) = 1024
        combined_dim = hidden_dim * 4

        # Classifier with residual connection
        self.fc1 = nn.Linear(combined_dim, 512)
        self.bn1 = norm_layer(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = norm_layer(256)
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = norm_layer(128)
        self.fc_out = nn.Linear(128, 1)

        self.dropout = nn.Dropout(dropout)

        # Residual projection (512 -> 256)
        self.residual_proj = nn.Linear(512, 256)

    def forward(
        self,
        drug_features: torch.Tensor,
        disease_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass with feature interactions.
        """
        # Encode
        drug_emb = self.drug_encoder(drug_features)
        disease_emb = self.disease_encoder(disease_features)

        # Feature interactions
        bilinear_interaction = self.bilinear(drug_emb, disease_emb)
        elementwise_product = drug_emb * disease_emb

        # Combine all features
        combined = torch.cat([
            drug_emb,
            disease_emb,
            bilinear_interaction,
            elementwise_product
        ], dim=1)

        # Classifier with residual
        x = self.dropout(F.relu(self.bn1(self.fc1(combined))))

        # Residual connection
        residual = self.residual_proj(x)
        x = self.dropout(F.relu(self.bn2(self.fc2(x))))
        x = x + residual  # Add residual

        x = self.dropout(F.relu(self.bn3(self.fc3(x))))
        logits = self.fc_out(x)

        return logits


class ImprovedMLPv2(nn.Module):
    """
    Alternative improved MLP with attention-based feature fusion.
    """

    def __init__(
        self,
        drug_dim: int,
        disease_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.3
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Drug encoder with 2 layers
        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Disease encoder with 2 layers
        self.disease_encoder = nn.Sequential(
            nn.Linear(disease_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Cross-attention for feature fusion
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)

        # Bilinear interaction
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, hidden_dim)

        # Combined: drug + disease + attended_drug + attended_disease + bilinear + elementwise = 6 * hidden_dim
        combined_dim = hidden_dim * 6

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(
        self,
        drug_features: torch.Tensor,
        disease_features: torch.Tensor
    ) -> torch.Tensor:
        # Encode
        drug_emb = self.drug_encoder(drug_features)
        disease_emb = self.disease_encoder(disease_features)

        # Cross-attention: drug attends to disease
        q_drug = self.query(drug_emb)
        k_disease = self.key(disease_emb)
        v_disease = self.value(disease_emb)

        attn_score = (q_drug * k_disease).sum(dim=-1, keepdim=True) / (self.hidden_dim ** 0.5)
        attn_weight = torch.sigmoid(attn_score)
        attended_drug = drug_emb + self.attn_dropout(attn_weight * v_disease)

        # Cross-attention: disease attends to drug
        q_disease = self.query(disease_emb)
        k_drug = self.key(drug_emb)
        v_drug = self.value(drug_emb)

        attn_score = (q_disease * k_drug).sum(dim=-1, keepdim=True) / (self.hidden_dim ** 0.5)
        attn_weight = torch.sigmoid(attn_score)
        attended_disease = disease_emb + self.attn_dropout(attn_weight * v_drug)

        # Feature interactions
        bilinear_interaction = self.bilinear(drug_emb, disease_emb)
        elementwise_product = drug_emb * disease_emb

        # Combine all features
        combined = torch.cat([
            drug_emb,
            disease_emb,
            attended_drug,
            attended_disease,
            bilinear_interaction,
            elementwise_product
        ], dim=1)

        return self.classifier(combined)


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance with optional label smoothing."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Apply label smoothing
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


if __name__ == "__main__":
    # Test models
    print("Testing improved models...")

    batch_size = 32
    drug_dim = 593
    disease_dim = 312

    drug_feat = torch.randn(batch_size, drug_dim)
    disease_feat = torch.randn(batch_size, disease_dim)

    # Test ImprovedMLP
    print("\n1. ImprovedMLP")
    model1 = ImprovedMLP(drug_dim, disease_dim)
    out1 = model1(drug_feat, disease_feat)
    print(f"   Output shape: {out1.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model1.parameters()):,}")

    # Test ImprovedMLPv2
    print("\n2. ImprovedMLPv2")
    model2 = ImprovedMLPv2(drug_dim, disease_dim)
    out2 = model2(drug_feat, disease_feat)
    print(f"   Output shape: {out2.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model2.parameters()):,}")
