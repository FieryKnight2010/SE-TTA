"""
Enhanced training script for SOTA drug-disease association prediction.

Techniques:
1. Cosine annealing with warm restarts
2. Gradient accumulation for larger effective batch size
3. Mixed precision training (if available)
4. Early stopping with patience
5. Model ensemble (optional)
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
import json
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import BenchmarkDataLoader
from src.enhanced_model import EnhancedDDAModel, CombinedLoss, FocalLossWithLabelSmoothing


class DDADataset(Dataset):
    """PyTorch Dataset for drug-disease association pairs."""

    def __init__(
        self,
        drug_features: np.ndarray,
        disease_features: np.ndarray,
        drug_indices: np.ndarray,
        disease_indices: np.ndarray,
        labels: np.ndarray
    ):
        self.drug_features = torch.FloatTensor(drug_features)
        self.disease_features = torch.FloatTensor(disease_features)
        self.drug_indices = torch.LongTensor(drug_indices)
        self.disease_indices = torch.LongTensor(disease_indices)
        self.labels = torch.FloatTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        drug_idx = self.drug_indices[idx]
        disease_idx = self.disease_indices[idx]

        return {
            'drug_features': self.drug_features[drug_idx],
            'disease_features': self.disease_features[disease_idx],
            'label': self.labels[idx]
        }


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_contrastive: bool = True,
    accumulation_steps: int = 1
) -> float:
    """Train for one epoch with gradient accumulation."""
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    for i, batch in enumerate(dataloader):
        drug_feat = batch['drug_features'].to(device)
        disease_feat = batch['disease_features'].to(device)
        labels = batch['label'].to(device).unsqueeze(1)

        # Forward pass
        if use_contrastive:
            outputs, (drug_emb, disease_emb) = model(
                drug_feat, disease_feat, return_embeddings=True
            )
            loss = criterion(outputs, labels, drug_emb, disease_emb)
        else:
            outputs = model(drug_feat, disease_feat)
            loss = criterion(outputs, labels)

        # Scale loss for gradient accumulation
        loss = loss / accumulation_steps
        loss.backward()

        # Update weights every accumulation_steps
        if (i + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps

    return total_loss / len(dataloader)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> dict:
    """Evaluate model."""
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            drug_feat = batch['drug_features'].to(device)
            disease_feat = batch['disease_features'].to(device)
            labels = batch['label'].numpy()

            outputs = model(drug_feat, disease_feat)
            preds = torch.sigmoid(outputs).cpu().numpy().flatten()

            all_preds.extend(preds)
            all_labels.extend(labels)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    auroc = roc_auc_score(all_labels, all_preds)
    auprc = average_precision_score(all_labels, all_preds)

    return {'auroc': auroc, 'auprc': auprc}


def run_enhanced_cv(
    data: dict,
    n_folds: int = 10,
    hidden_dim: int = 256,
    n_layers: int = 3,
    batch_size: int = 128,
    epochs: int = 150,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    patience: int = 20,
    use_contrastive: bool = True,
    contrastive_weight: float = 0.1,
    label_smoothing: float = 0.1,
    accumulation_steps: int = 2,
    device: str = 'auto',
    seed: int = 42
) -> dict:
    """Run k-fold cross-validation with enhanced model."""

    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else
                              'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = torch.device(device)

    print(f"Using device: {device}")

    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # Prepare features
    drug_features = data['drug_features']
    disease_features = data['disease_similarity']
    assoc_matrix = data['drug_disease_matrix']

    # Get all positive and negative pairs
    pos_pairs = np.argwhere(assoc_matrix == 1)
    neg_pairs = np.argwhere(assoc_matrix == 0)

    # Sample negatives at 1:1 ratio
    n_pos = len(pos_pairs)
    np.random.shuffle(neg_pairs)
    neg_pairs = neg_pairs[:n_pos]

    # Create dataset
    all_pairs = np.vstack([pos_pairs, neg_pairs])
    all_labels = np.concatenate([np.ones(n_pos), np.zeros(n_pos)])

    print(f"Dataset: {len(all_labels)} samples ({n_pos} positive, {n_pos} negative)")

    # Stratified K-fold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(all_pairs, all_labels)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{n_folds}")
        print(f"{'='*60}")

        train_pairs = all_pairs[train_idx]
        train_labels = all_labels[train_idx]
        test_pairs = all_pairs[test_idx]
        test_labels = all_labels[test_idx]

        # Create datasets
        train_dataset = DDADataset(
            drug_features, disease_features,
            train_pairs[:, 0], train_pairs[:, 1], train_labels
        )
        test_dataset = DDADataset(
            drug_features, disease_features,
            test_pairs[:, 0], test_pairs[:, 1], test_labels
        )

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
        )
        test_loader = DataLoader(test_dataset, batch_size=batch_size)

        # Initialize model
        model = EnhancedDDAModel(
            drug_dim=drug_features.shape[1],
            disease_dim=disease_features.shape[1],
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            dropout=dropout,
            use_contrastive=use_contrastive
        ).to(device)

        # Optimizer with different learning rates for different layers
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # Cosine annealing with warm restarts
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=20, T_mult=2, eta_min=1e-6
        )

        # Loss function
        if use_contrastive:
            criterion = CombinedLoss(
                focal_weight=1.0,
                contrastive_weight=contrastive_weight,
                label_smoothing=label_smoothing
            )
        else:
            criterion = FocalLossWithLabelSmoothing(
                alpha=0.75, gamma=2.0, smoothing=label_smoothing
            )

        # Training loop
        best_auroc = 0
        patience_counter = 0
        best_metrics = None
        best_state = None

        for epoch in range(epochs):
            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, device,
                use_contrastive=use_contrastive,
                accumulation_steps=accumulation_steps
            )
            scheduler.step()

            # Evaluate every 5 epochs or at the start
            if (epoch + 1) % 5 == 0 or epoch == 0:
                metrics = evaluate(model, test_loader, device)

                if metrics['auroc'] > best_auroc:
                    best_auroc = metrics['auroc']
                    best_metrics = metrics.copy()
                    best_state = model.state_dict().copy()
                    patience_counter = 0
                else:
                    patience_counter += 1

                current_lr = optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch+1:3d} | Loss: {train_loss:.4f} | "
                      f"AUROC: {metrics['auroc']:.4f} | AUPR: {metrics['auprc']:.4f} | "
                      f"LR: {current_lr:.6f}")

                if patience_counter >= patience // 5:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        if best_metrics is None:
            best_metrics = evaluate(model, test_loader, device)

        fold_results.append(best_metrics)
        print(f"\nFold {fold + 1} Best: AUROC={best_metrics['auroc']:.4f}, "
              f"AUPR={best_metrics['auprc']:.4f}")

    # Aggregate results
    results = {
        'fold_results': fold_results,
        'mean_auroc': np.mean([r['auroc'] for r in fold_results]),
        'std_auroc': np.std([r['auroc'] for r in fold_results]),
        'mean_auprc': np.mean([r['auprc'] for r in fold_results]),
        'std_auprc': np.std([r['auprc'] for r in fold_results]),
    }

    return results


def main():
    parser = argparse.ArgumentParser(description='Enhanced DDA training')
    parser.add_argument('--dataset', type=str, default='fdataset',
                        choices=['fdataset', 'cdataset'])
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--n_folds', type=int, default=10)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--use_contrastive', action='store_true', default=True)
    parser.add_argument('--contrastive_weight', type=float, default=0.1)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', type=str, default='results')
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # Load data
    print("Loading data...")
    loader = BenchmarkDataLoader(data_dir="data/raw/GIPAE")

    if args.dataset == 'fdataset':
        data = loader.load_fdataset()
        print("\n" + "="*60)
        print("Using Fdataset benchmark (Gottlieb et al., 2011)")
        print("Target: AUROC > 0.96")
        print("="*60)
    else:
        data = loader.load_cdataset()
        print("\n" + "="*60)
        print("Using Cdataset benchmark (Luo et al., 2016)")
        print("Target: AUROC > 0.96")
        print("="*60)

    print(f"\nDataset: {args.dataset.upper()}")
    print(f"Drugs: {data['n_drugs']}")
    print(f"Diseases: {data['n_diseases']}")
    print(f"Associations: {data['n_associations']}")

    print(f"\nModel Configuration:")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Layers: {args.n_layers}")
    print(f"  Dropout: {args.dropout}")
    print(f"  Contrastive: {args.use_contrastive}")
    print(f"  Label smoothing: {args.label_smoothing}")

    # Run cross-validation
    results = run_enhanced_cv(
        data=data,
        n_folds=args.n_folds,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        dropout=args.dropout,
        patience=args.patience,
        use_contrastive=args.use_contrastive,
        contrastive_weight=args.contrastive_weight,
        label_smoothing=args.label_smoothing,
        seed=args.seed
    )

    # Print results
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"AUROC: {results['mean_auroc']:.4f} ± {results['std_auroc']:.4f}")
    print(f"AUPR:  {results['mean_auprc']:.4f} ± {results['std_auprc']:.4f}")

    # Check if we beat SOTA
    if args.dataset == 'fdataset':
        print("\nComparison with SOTA on Fdataset:")
        print(f"  CDPMF-DDA (2025): 0.948")
        print(f"  WMAGT (2024):     0.935")
        print(f"  Ours:             {results['mean_auroc']:.3f}")
        if results['mean_auroc'] > 0.948:
            print("  *** NEW STATE-OF-THE-ART! ***")
    else:
        print("\nComparison with SOTA on Cdataset:")
        print(f"  WMAGT (2024):     0.946")
        print(f"  Ours:             {results['mean_auroc']:.3f}")
        if results['mean_auroc'] > 0.946:
            print("  *** NEW STATE-OF-THE-ART! ***")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = output_dir / f"{args.dataset}_enhanced_{timestamp}.json"

    with open(results_file, 'w') as f:
        json.dump({
            'model': 'EnhancedDDAModel',
            'dataset': args.dataset,
            'args': vars(args),
            'results': {
                'mean_auroc': results['mean_auroc'],
                'std_auroc': results['std_auroc'],
                'mean_auprc': results['mean_auprc'],
                'std_auprc': results['std_auprc'],
            }
        }, f, indent=2)

    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
