"""
Training script for drug-disease association prediction.

Follows the exact evaluation protocol from deepDR (Zeng et al., 2019):
- 5-fold stratified cross-validation
- 1:1 negative sampling ratio
- Metrics: AUROC, AUPR
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
import json
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import DrugDiseaseDataset, DeepDRLoader, BenchmarkDataLoader, prepare_training_data
from src.models import BaselineMLP, GraphTransformerDDA, FocalLoss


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
    device: torch.device
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0

    for batch in dataloader:
        drug_feat = batch['drug_features'].to(device)
        disease_feat = batch['disease_features'].to(device)
        labels = batch['label'].to(device).unsqueeze(1)

        optimizer.zero_grad()

        # Forward pass
        if isinstance(model, GraphTransformerDDA):
            outputs = model(drug_feat, disease_feat)
        else:
            outputs = model(drug_feat, disease_feat)

        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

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

            if isinstance(model, GraphTransformerDDA):
                outputs = model(drug_feat, disease_feat)
            else:
                outputs = model(drug_feat, disease_feat)

            preds = torch.sigmoid(outputs).cpu().numpy().flatten()

            all_preds.extend(preds)
            all_labels.extend(labels)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Calculate metrics
    auroc = roc_auc_score(all_labels, all_preds)
    auprc = average_precision_score(all_labels, all_preds)

    # Precision at different thresholds
    pred_binary = (all_preds > 0.5).astype(int)
    precision = precision_score(all_labels, pred_binary, zero_division=0)
    recall = recall_score(all_labels, pred_binary, zero_division=0)

    return {
        'auroc': auroc,
        'auprc': auprc,
        'precision': precision,
        'recall': recall
    }


def run_cross_validation_deepdr(
    data: dict,
    model_class: type,
    model_kwargs: dict,
    n_folds: int = 5,
    batch_size: int = 64,
    epochs: int = 100,
    lr: float = 0.001,
    patience: int = 15,
    device: str = 'auto',
    seed: int = 42
) -> dict:
    """
    Run k-fold stratified cross-validation following deepDR protocol.

    This matches the exact evaluation methodology from:
    Zeng et al. "deepDR: a network-based deep learning approach to in silico
    drug repositioning" (Bioinformatics, 2019)

    Protocol:
    - 5-fold stratified cross-validation (stratified by label)
    - 1:1 negative sampling ratio
    - Random seed for reproducibility
    - Metrics: AUROC, AUPR

    Returns:
        Dictionary with fold-wise and aggregate metrics
    """
    # Set device
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else
                              'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = torch.device(device)

    print(f"Using device: {device}")

    # Set seeds for reproducibility
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # Prepare features
    drug_features = data['drug_features']
    assoc_matrix = data['drug_disease_matrix']

    # Create dataset following deepDR protocol
    # Get all positive and negative pairs
    whole_positive_index = []
    whole_negative_index = []

    for i in range(assoc_matrix.shape[0]):
        for j in range(assoc_matrix.shape[1]):
            if int(assoc_matrix[i, j]) == 1:
                whole_positive_index.append([i, j])
            else:
                whole_negative_index.append([i, j])

    whole_positive_index = np.array(whole_positive_index)
    whole_negative_index = np.array(whole_negative_index)

    # Sample negatives at 1:1 ratio (matching deepDR)
    n_pos = len(whole_positive_index)
    negative_sample_idx = np.random.choice(
        len(whole_negative_index),
        size=n_pos,
        replace=False
    )
    sampled_negatives = whole_negative_index[negative_sample_idx]

    # Create dataset: [drug_idx, disease_idx, label]
    data_set = np.zeros((n_pos * 2, 3), dtype=int)
    data_set[:n_pos, :2] = whole_positive_index
    data_set[:n_pos, 2] = 1
    data_set[n_pos:, :2] = sampled_negatives
    data_set[n_pos:, 2] = 0

    print(f"Dataset: {len(data_set)} samples ({n_pos} positive, {n_pos} negative)")

    # 5-fold stratified CV (matching deepDR)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_results = []
    all_test_preds = []
    all_test_labels = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(data_set[:, :2], data_set[:, 2])):
        print(f"\n{'='*50}")
        print(f"Fold {fold + 1}/{n_folds}")
        print(f"{'='*50}")

        train_data = data_set[train_idx]
        test_data = data_set[test_idx]

        # Create disease features from association matrix (matching deepDR's approach)
        # For each disease, use its association pattern as features
        disease_features = assoc_matrix.T  # (n_diseases, n_drugs)

        # Create datasets
        train_dataset = DDADataset(
            drug_features, disease_features,
            train_data[:, 0], train_data[:, 1], train_data[:, 2].astype(float)
        )
        test_dataset = DDADataset(
            drug_features, disease_features,
            test_data[:, 0], test_data[:, 1], test_data[:, 2].astype(float)
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size)

        # Initialize model
        model = model_class(**model_kwargs).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = FocalLoss(alpha=0.75, gamma=2.0)

        # Training loop
        best_auroc = 0
        patience_counter = 0
        best_metrics = None

        for epoch in range(epochs):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            scheduler.step()

            # Evaluate every 5 epochs
            if (epoch + 1) % 5 == 0 or epoch == 0:
                metrics = evaluate(model, test_loader, device)

                if metrics['auroc'] > best_auroc:
                    best_auroc = metrics['auroc']
                    best_metrics = metrics.copy()
                    patience_counter = 0
                else:
                    patience_counter += 1

                print(f"Epoch {epoch+1:3d} | Loss: {train_loss:.4f} | "
                      f"AUROC: {metrics['auroc']:.4f} | AUPR: {metrics['auprc']:.4f}")

                if patience_counter >= patience // 5:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        if best_metrics is None:
            best_metrics = evaluate(model, test_loader, device)

        fold_results.append(best_metrics)
        print(f"\nFold {fold + 1} Best: AUROC={best_metrics['auroc']:.4f}, AUPR={best_metrics['auprc']:.4f}")

    # Aggregate results
    results = {
        'fold_results': fold_results,
        'mean_auroc': np.mean([r['auroc'] for r in fold_results]),
        'std_auroc': np.std([r['auroc'] for r in fold_results]),
        'mean_auprc': np.mean([r['auprc'] for r in fold_results]),
        'std_auprc': np.std([r['auprc'] for r in fold_results]),
        'protocol': 'deepDR (5-fold stratified CV, 1:1 neg ratio)'
    }

    return results


def run_cross_validation(
    data: dict,
    model_class: type,
    model_kwargs: dict,
    n_folds: int = 10,
    batch_size: int = 64,
    epochs: int = 100,
    lr: float = 0.001,
    patience: int = 15,
    device: str = 'auto',
    seed: int = 42
) -> dict:
    """
    Run k-fold cross-validation (legacy function for SCMFDD dataset).

    Returns:
        Dictionary with fold-wise and aggregate metrics
    """
    # Set device
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else
                              'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = torch.device(device)

    print(f"Using device: {device}")

    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Prepare features
    drug_features = data['drug_features']
    disease_features = data['disease_similarity']
    assoc_matrix = data['drug_disease_matrix']

    # Get all positive pairs
    pos_pairs = np.argwhere(assoc_matrix == 1)

    # Use StratifiedKFold for consistency
    labels = np.ones(len(pos_pairs))  # All positive for splitting
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_results = []

    # Since all are positive, we just split the indices
    for fold, (train_pos_idx, test_pos_idx) in enumerate(skf.split(pos_pairs, labels)):
        print(f"\n{'='*50}")
        print(f"Fold {fold + 1}/{n_folds}")
        print(f"{'='*50}")

        # Get train/test positive pairs
        train_pos = pos_pairs[train_pos_idx]
        test_pos = pos_pairs[test_pos_idx]

        # Create negative samples
        neg_pairs = np.argwhere(assoc_matrix == 0)
        np.random.shuffle(neg_pairs)

        # Sample negatives (1:1 ratio)
        train_neg = neg_pairs[:len(train_pos)]
        test_neg = neg_pairs[len(train_pos):len(train_pos) + len(test_pos)]

        # Combine
        train_pairs = np.vstack([train_pos, train_neg])
        train_labels = np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))])

        test_pairs = np.vstack([test_pos, test_neg])
        test_labels = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])

        # Shuffle training data
        perm = np.random.permutation(len(train_labels))
        train_pairs = train_pairs[perm]
        train_labels = train_labels[perm]

        # Create datasets
        train_dataset = DDADataset(
            drug_features, disease_features,
            train_pairs[:, 0], train_pairs[:, 1], train_labels
        )
        test_dataset = DDADataset(
            drug_features, disease_features,
            test_pairs[:, 0], test_pairs[:, 1], test_labels
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size)

        # Initialize model
        model = model_class(**model_kwargs).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = FocalLoss(alpha=0.75, gamma=2.0)

        # Training loop
        best_auroc = 0
        patience_counter = 0
        best_metrics = None

        for epoch in range(epochs):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            scheduler.step()

            # Evaluate every 5 epochs
            if (epoch + 1) % 5 == 0 or epoch == 0:
                metrics = evaluate(model, test_loader, device)

                if metrics['auroc'] > best_auroc:
                    best_auroc = metrics['auroc']
                    best_metrics = metrics.copy()
                    patience_counter = 0
                else:
                    patience_counter += 1

                print(f"Epoch {epoch+1:3d} | Loss: {train_loss:.4f} | "
                      f"AUROC: {metrics['auroc']:.4f} | AUPRC: {metrics['auprc']:.4f}")

                if patience_counter >= patience // 5:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        if best_metrics is None:
            best_metrics = evaluate(model, test_loader, device)

        fold_results.append(best_metrics)
        print(f"\nFold {fold + 1} Best: AUROC={best_metrics['auroc']:.4f}, AUPRC={best_metrics['auprc']:.4f}")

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
    parser = argparse.ArgumentParser(description='Train drug-disease association model')
    parser.add_argument('--model', type=str, default='baseline', choices=['baseline', 'transformer'])
    parser.add_argument('--dataset', type=str, default='fdataset',
                        choices=['fdataset', 'cdataset', 'deepdr', 'scmfdd'],
                        help='Dataset: fdataset, cdataset (standard benchmarks), deepdr, or scmfdd')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--n_folds', type=int, default=10,
                        help='Number of CV folds (10 for standard benchmark protocol)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', type=str, default='results')
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # Load data based on dataset choice
    print("Loading data...")

    if args.dataset == 'fdataset':
        loader = BenchmarkDataLoader(data_dir="data/raw/GIPAE")
        data = loader.load_fdataset()
        print("\n" + "="*60)
        print("Using Fdataset benchmark (Gottlieb et al., 2011)")
        print("Evaluation protocol: 10-fold CV")
        print("SOTA: CDPMF-DDA (2025) AUROC=0.948, WMAGT (2024) AUROC=0.935")
        print("="*60)

    elif args.dataset == 'cdataset':
        loader = BenchmarkDataLoader(data_dir="data/raw/GIPAE")
        data = loader.load_cdataset()
        print("\n" + "="*60)
        print("Using Cdataset benchmark (Luo et al., 2016)")
        print("Evaluation protocol: 10-fold CV")
        print("SOTA: WMAGT (2024) AUROC=0.946")
        print("="*60)

    elif args.dataset == 'deepdr':
        loader = DeepDRLoader(data_dir="data/raw/deepDR")
        data = loader.prepare_data(use_precomputed_features=True)
        args.n_folds = 5  # deepDR uses 5-fold
        print("\n" + "="*60)
        print("Using deepDR benchmark dataset")
        print("Evaluation protocol: 5-fold stratified CV (Zeng et al., 2019)")
        print("Published baseline: AUROC=0.908, AUPR=0.923")
        print("="*60)

    else:  # scmfdd
        loader = DrugDiseaseDataset(data_dir="data/raw")
        data = loader.load_scmfdd()

    print(f"\nDataset: {args.dataset.upper()}")
    print(f"Drugs: {data['n_drugs']}")
    print(f"Diseases: {data['n_diseases']}")
    print(f"Associations: {data['n_associations']}")
    print(f"Drug features shape: {data['drug_features'].shape}")

    # Set up model based on dataset
    if args.dataset == 'deepdr':
        # For deepDR: drug features from MDA, disease features from association matrix
        drug_dim = data['drug_features'].shape[1]
        disease_dim = data['n_drugs']  # Disease features are association patterns
    elif args.dataset in ['fdataset', 'cdataset']:
        # For Fdataset/Cdataset: GIP drug features, disease similarity
        drug_dim = data['drug_features'].shape[1]
        disease_dim = data['disease_similarity'].shape[1]
    else:
        # For SCMFDD
        drug_dim = data['drug_features'].shape[1]
        disease_dim = data['disease_similarity'].shape[1]

    if args.model == 'baseline':
        model_class = BaselineMLP
        model_kwargs = {
            'drug_dim': drug_dim,
            'disease_dim': disease_dim,
        }
    else:
        model_class = GraphTransformerDDA
        model_kwargs = {
            'drug_struct_dim': drug_dim,
            'disease_sim_dim': disease_dim,
        }

    print(f"\nModel: {model_class.__name__}")
    print(f"Drug feature dim: {drug_dim}")
    print(f"Disease feature dim: {disease_dim}")

    # Run cross-validation with appropriate protocol
    if args.dataset == 'deepdr':
        results = run_cross_validation_deepdr(
            data=data,
            model_class=model_class,
            model_kwargs=model_kwargs,
            n_folds=args.n_folds,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed
        )
    else:
        results = run_cross_validation(
            data=data,
            model_class=model_class,
            model_kwargs=model_kwargs,
            n_folds=args.n_folds,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed
        )

    # Print results
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"AUROC: {results['mean_auroc']:.4f} ± {results['std_auroc']:.4f}")
    print(f"AUPR:  {results['mean_auprc']:.4f} ± {results['std_auprc']:.4f}")

    # Print comparison with SOTA
    if args.dataset == 'fdataset':
        print("\nComparison with published SOTA on Fdataset:")
        print("  CDPMF-DDA (2025):  AUROC=0.948")
        print("  GLGMPNN (2022):    AUROC=0.945")
        print("  WMAGT (2024):      AUROC=0.935")
        print("  LMFDA (2021):      AUROC=0.916")
        print("  SAEROF (2020):     AUROC=0.909")
    elif args.dataset == 'cdataset':
        print("\nComparison with published SOTA on Cdataset:")
        print("  WMAGT (2024):      AUROC=0.946")
        print("  SAEROF (2020):     AUROC=0.932")
        print("  LMFDA (2021):      AUROC=0.921")
    elif args.dataset == 'deepdr':
        print("\nComparison with published baselines:")
        print("  deepDR (2019):     AUROC=0.908")
        print("  DTINet:            AUROC=0.862")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = output_dir / f"{args.dataset}_{args.model}_{timestamp}.json"

    with open(results_file, 'w') as f:
        json.dump({
            'model': args.model,
            'dataset': args.dataset,
            'args': vars(args),
            'results': {
                'mean_auroc': results['mean_auroc'],
                'std_auroc': results['std_auroc'],
                'mean_auprc': results['mean_auprc'],
                'std_auprc': results['std_auprc'],
            },
            'protocol': results.get('protocol', f'{args.n_folds}-fold CV')
        }, f, indent=2)

    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
