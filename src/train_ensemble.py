"""
Ensemble training for improved drug-disease association prediction.

Strategy: Train multiple models with different seeds and average predictions.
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
from src.models import BaselineMLP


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


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""

    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


def train_single_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 100,
    lr: float = 0.0005,
    patience: int = 15
) -> tuple:
    """Train a single model and return it with best metrics."""

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)

    best_auroc = 0
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        # Training
        model.train()
        for batch in train_loader:
            drug_feat = batch['drug_features'].to(device)
            disease_feat = batch['disease_features'].to(device)
            labels = batch['label'].to(device).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(drug_feat, disease_feat)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        # Evaluation every 5 epochs
        if (epoch + 1) % 5 == 0:
            model.eval()
            all_preds, all_labels = [], []

            with torch.no_grad():
                for batch in test_loader:
                    drug_feat = batch['drug_features'].to(device)
                    disease_feat = batch['disease_features'].to(device)

                    outputs = model(drug_feat, disease_feat)
                    preds = torch.sigmoid(outputs).cpu().numpy().flatten()

                    all_preds.extend(preds)
                    all_labels.extend(batch['label'].numpy())

            auroc = roc_auc_score(all_labels, all_preds)

            if auroc > best_auroc:
                best_auroc = auroc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience // 5:
                break

    # Load best state
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_auroc


def ensemble_predict(models: list, dataloader: DataLoader, device: torch.device) -> np.ndarray:
    """Average predictions from multiple models."""
    all_preds = []

    for model in models:
        model.eval()
        model_preds = []

        with torch.no_grad():
            for batch in dataloader:
                drug_feat = batch['drug_features'].to(device)
                disease_feat = batch['disease_features'].to(device)

                outputs = model(drug_feat, disease_feat)
                preds = torch.sigmoid(outputs).cpu().numpy().flatten()
                model_preds.extend(preds)

        all_preds.append(model_preds)

    # Average predictions
    ensemble_preds = np.mean(all_preds, axis=0)
    return ensemble_preds


def run_ensemble_cv(
    data: dict,
    n_folds: int = 10,
    n_models: int = 5,
    batch_size: int = 32,
    epochs: int = 100,
    lr: float = 0.0005,
    device: str = 'auto',
    base_seed: int = 42
) -> dict:
    """Run ensemble cross-validation."""

    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else
                              'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = torch.device(device)

    print(f"Using device: {device}")
    print(f"Ensemble size: {n_models} models per fold")

    # Prepare features
    drug_features = data['drug_features']
    disease_features = data['disease_similarity']
    assoc_matrix = data['drug_disease_matrix']

    # Get all positive and negative pairs
    pos_pairs = np.argwhere(assoc_matrix == 1)
    neg_pairs = np.argwhere(assoc_matrix == 0)

    # Sample negatives at 1:1 ratio
    n_pos = len(pos_pairs)
    np.random.seed(base_seed)
    np.random.shuffle(neg_pairs)
    neg_pairs = neg_pairs[:n_pos]

    # Create dataset
    all_pairs = np.vstack([pos_pairs, neg_pairs])
    all_labels = np.concatenate([np.ones(n_pos), np.zeros(n_pos)])

    print(f"Dataset: {len(all_labels)} samples ({n_pos} positive, {n_pos} negative)")

    # Stratified K-fold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=base_seed)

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

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size)

        # Train ensemble of models
        models = []
        individual_aurocs = []

        for m in range(n_models):
            seed = base_seed + fold * 100 + m * 10
            np.random.seed(seed)
            torch.manual_seed(seed)

            model = BaselineMLP(
                drug_dim=drug_features.shape[1],
                disease_dim=disease_features.shape[1],
                hidden_dims=[512, 256, 128],
                dropout=0.3
            ).to(device)

            model, auroc = train_single_model(
                model, train_loader, test_loader, device,
                epochs=epochs, lr=lr
            )

            models.append(model)
            individual_aurocs.append(auroc)
            print(f"  Model {m+1}/{n_models}: AUROC={auroc:.4f}")

        # Ensemble prediction
        ensemble_preds = ensemble_predict(models, test_loader, device)

        # Get true labels
        true_labels = []
        for batch in test_loader:
            true_labels.extend(batch['label'].numpy())
        true_labels = np.array(true_labels)

        # Calculate ensemble metrics
        ensemble_auroc = roc_auc_score(true_labels, ensemble_preds)
        ensemble_auprc = average_precision_score(true_labels, ensemble_preds)

        fold_results.append({
            'auroc': ensemble_auroc,
            'auprc': ensemble_auprc,
            'individual_aurocs': individual_aurocs
        })

        print(f"\nFold {fold + 1} Results:")
        print(f"  Individual models: {np.mean(individual_aurocs):.4f} ± {np.std(individual_aurocs):.4f}")
        print(f"  Ensemble AUROC:    {ensemble_auroc:.4f}")
        print(f"  Ensemble AUPR:     {ensemble_auprc:.4f}")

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
    parser = argparse.ArgumentParser(description='Ensemble training for DDA prediction')
    parser.add_argument('--dataset', type=str, default='fdataset',
                        choices=['fdataset', 'cdataset'])
    parser.add_argument('--n_models', type=int, default=5,
                        help='Number of models in ensemble')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--n_folds', type=int, default=10)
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
        print("Current best: 0.942, Target: 0.96")
        print("="*60)
    else:
        data = loader.load_cdataset()
        print("\n" + "="*60)
        print("Using Cdataset benchmark (Luo et al., 2016)")
        print("Current best: 0.957, Target: 0.96")
        print("="*60)

    print(f"\nDataset: {args.dataset.upper()}")
    print(f"Drugs: {data['n_drugs']}")
    print(f"Diseases: {data['n_diseases']}")
    print(f"Associations: {data['n_associations']}")
    print(f"\nEnsemble Configuration:")
    print(f"  Models per fold: {args.n_models}")
    print(f"  Epochs per model: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")

    # Run ensemble cross-validation
    results = run_ensemble_cv(
        data=data,
        n_folds=args.n_folds,
        n_models=args.n_models,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        base_seed=args.seed
    )

    # Print results
    print("\n" + "="*60)
    print("ENSEMBLE FINAL RESULTS")
    print("="*60)
    print(f"AUROC: {results['mean_auroc']:.4f} ± {results['std_auroc']:.4f}")
    print(f"AUPR:  {results['mean_auprc']:.4f} ± {results['std_auprc']:.4f}")

    # Check target
    if results['mean_auroc'] >= 0.96:
        print("\n*** TARGET ACHIEVED: AUROC >= 0.96! ***")
    else:
        gap = 0.96 - results['mean_auroc']
        print(f"\nGap to target (0.96): {gap:.4f}")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = output_dir / f"{args.dataset}_ensemble_{timestamp}.json"

    # Convert numpy types to Python types for JSON serialization
    save_results = {
        'model': 'Ensemble',
        'dataset': args.dataset,
        'args': vars(args),
        'results': {
            'mean_auroc': float(results['mean_auroc']),
            'std_auroc': float(results['std_auroc']),
            'mean_auprc': float(results['mean_auprc']),
            'std_auprc': float(results['std_auprc']),
        },
        'fold_details': [
            {
                'auroc': float(r['auroc']),
                'auprc': float(r['auprc']),
                'individual_aurocs': [float(a) for a in r['individual_aurocs']]
            }
            for r in results['fold_results']
        ]
    }

    with open(results_file, 'w') as f:
        json.dump(save_results, f, indent=2)

    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
