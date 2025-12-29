"""
Generate ROC curve data points and Epilepsy case study for the paper.
"""

import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, roc_auc_score
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))
from src.data_loader import BenchmarkDataLoader


class BaselineMLP(nn.Module):
    def __init__(self, drug_dim, disease_dim, hidden_dim=256):
        super().__init__()
        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.disease_encoder = nn.Sequential(
            nn.Linear(disease_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, drug_feat, disease_feat):
        h_drug = self.drug_encoder(drug_feat)
        h_disease = self.disease_encoder(disease_feat)
        h = torch.cat([h_drug, h_disease], dim=-1)
        return self.classifier(h).squeeze(-1)


def train_and_get_predictions(drug_features, disease_features, pairs, labels,
                               train_idx, test_idx, device='cpu', epochs=100):
    """Train model and return test predictions."""
    drug_dim = drug_features.shape[1]
    disease_dim = disease_features.shape[1]

    model = BaselineMLP(drug_dim, disease_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)

    # Prepare data
    train_pairs = pairs[train_idx]
    train_labels = labels[train_idx]
    test_pairs = pairs[test_idx]
    test_labels = labels[test_idx]

    train_drug = torch.FloatTensor(drug_features[train_pairs[:, 0]]).to(device)
    train_disease = torch.FloatTensor(disease_features[train_pairs[:, 1]]).to(device)
    train_y = torch.FloatTensor(train_labels).to(device)

    # Training
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(train_drug, train_disease)
        loss = F.binary_cross_entropy_with_logits(pred, train_y)
        loss.backward()
        optimizer.step()

    # Get predictions
    model.eval()
    test_drug = torch.FloatTensor(drug_features[test_pairs[:, 0]]).to(device)
    test_disease = torch.FloatTensor(disease_features[test_pairs[:, 1]]).to(device)

    with torch.no_grad():
        test_pred = torch.sigmoid(model(test_drug, test_disease)).cpu().numpy()

    return test_pred, test_labels


def generate_roc_data():
    """Generate ROC curve data points for all methods."""
    print("Loading data...")
    loader = BenchmarkDataLoader(data_dir="data/raw/GIPAE")
    data = loader.load_fdataset()

    drug_features = data['drug_features']
    disease_features = data['disease_similarity']
    assoc_matrix = data['drug_disease_matrix']

    # Create pairs
    pos_pairs = np.argwhere(assoc_matrix == 1)
    neg_pairs_all = np.argwhere(assoc_matrix == 0)
    np.random.seed(42)
    np.random.shuffle(neg_pairs_all)
    neg_pairs = neg_pairs_all[:len(pos_pairs)]

    all_pairs = np.vstack([pos_pairs, neg_pairs])
    all_labels = np.concatenate([np.ones(len(pos_pairs)), np.zeros(len(neg_pairs))])

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Collect all predictions across folds
    all_preds = []
    all_true = []

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    print("Training and collecting predictions...")
    for fold, (train_idx, test_idx) in enumerate(skf.split(all_pairs, all_labels)):
        print(f"  Fold {fold+1}/10...")
        preds, labels = train_and_get_predictions(
            drug_features, disease_features, all_pairs, all_labels,
            train_idx, test_idx, device=device, epochs=100
        )
        all_preds.extend(preds)
        all_true.extend(labels)

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)

    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(all_true, all_preds)
    auroc = roc_auc_score(all_true, all_preds)

    print(f"\nAUROC: {auroc:.4f}")

    # Sample points for TikZ (select ~15 points)
    indices = np.linspace(0, len(fpr)-1, 15, dtype=int)

    print("\n% ROC curve data for TikZ (FPR, TPR):")
    print("% Scale: multiply by 6 for the figure coordinates")
    coords = []
    for i in indices:
        coords.append(f"({fpr[i]*6:.2f},{tpr[i]*6:.2f})")
    print(" ".join(coords))

    return fpr, tpr, auroc


def epilepsy_case_study():
    """Generate epilepsy case study - find novel predictions."""
    print("\n" + "="*60)
    print("EPILEPSY CASE STUDY")
    print("="*60)

    # Load data
    loader = BenchmarkDataLoader(data_dir="data/raw/GIPAE")
    data = loader.load_fdataset()

    drug_features = data['drug_features']
    disease_features = data['disease_similarity']
    assoc_matrix = data['drug_disease_matrix']

    # Load drug and disease names
    df = pd.read_csv("data/raw/GIPAE/drug-disease-whole.csv", header=None, names=['drug', 'disease'])

    drugs = sorted(df['drug'].unique())
    diseases = sorted(df['disease'].unique())

    drug_to_idx = {d: i for i, d in enumerate(drugs)}
    disease_to_idx = {d: i for i, d in enumerate(diseases)}

    # Find epilepsy-related diseases
    epilepsy_diseases = [d for d in diseases if 'epilep' in d.lower() or 'seizure' in d.lower() or 'convuls' in d.lower()]
    print(f"\nFound {len(epilepsy_diseases)} epilepsy-related diseases:")
    for d in epilepsy_diseases[:10]:
        print(f"  - {d}")
    if len(epilepsy_diseases) > 10:
        print(f"  ... and {len(epilepsy_diseases) - 10} more")

    # Get known drugs for epilepsy
    known_epilepsy_drugs = set()
    for _, row in df.iterrows():
        if any(ep in row['disease'].lower() for ep in ['epilep', 'seizure', 'convuls']):
            known_epilepsy_drugs.add(row['drug'])

    print(f"\nKnown epilepsy drugs in dataset: {len(known_epilepsy_drugs)}")
    print("Examples:", list(known_epilepsy_drugs)[:10])

    # Train model on all data
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    pos_pairs = np.argwhere(assoc_matrix == 1)
    neg_pairs_all = np.argwhere(assoc_matrix == 0)
    np.random.seed(42)
    np.random.shuffle(neg_pairs_all)
    neg_pairs = neg_pairs_all[:len(pos_pairs)]

    all_pairs = np.vstack([pos_pairs, neg_pairs])
    all_labels = np.concatenate([np.ones(len(pos_pairs)), np.zeros(len(neg_pairs))])

    drug_dim = drug_features.shape[1]
    disease_dim = disease_features.shape[1]

    model = BaselineMLP(drug_dim, disease_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)

    train_drug = torch.FloatTensor(drug_features[all_pairs[:, 0]]).to(device)
    train_disease = torch.FloatTensor(disease_features[all_pairs[:, 1]]).to(device)
    train_y = torch.FloatTensor(all_labels).to(device)

    print("\nTraining model...")
    model.train()
    for epoch in range(100):
        optimizer.zero_grad()
        pred = model(train_drug, train_disease)
        loss = F.binary_cross_entropy_with_logits(pred, train_y)
        loss.backward()
        optimizer.step()

    # Get predictions for all unknown drug-epilepsy pairs
    model.eval()

    # Pick a representative epilepsy disease
    target_disease = "Epilepsy, Absence"
    if target_disease not in disease_to_idx:
        # Find closest match
        for d in epilepsy_diseases:
            if 'absence' in d.lower():
                target_disease = d
                break
        else:
            target_disease = epilepsy_diseases[0]

    print(f"\nTarget disease: {target_disease}")
    disease_idx = disease_to_idx[target_disease]

    # Get predictions for all drugs not known to treat this disease
    novel_predictions = []

    for drug_name, drug_idx in drug_to_idx.items():
        if assoc_matrix[drug_idx, disease_idx] == 0:  # Unknown association
            drug_feat = torch.FloatTensor(drug_features[drug_idx:drug_idx+1]).to(device)
            disease_feat = torch.FloatTensor(disease_features[disease_idx:disease_idx+1]).to(device)

            with torch.no_grad():
                pred = torch.sigmoid(model(drug_feat, disease_feat)).item()

            novel_predictions.append({
                'drug': drug_name,
                'score': pred,
                'known_epilepsy_drug': drug_name in known_epilepsy_drugs
            })

    # Sort by score
    novel_predictions.sort(key=lambda x: x['score'], reverse=True)

    print(f"\nTop 15 Novel Predictions for '{target_disease}':")
    print("-" * 70)
    print(f"{'Rank':<5} {'Drug':<30} {'Score':<10} {'Known AED'}")
    print("-" * 70)

    for i, pred in enumerate(novel_predictions[:15]):
        aed_status = "Yes" if pred['known_epilepsy_drug'] else "No"
        print(f"{i+1:<5} {pred['drug']:<30} {pred['score']:.4f}     {aed_status}")

    # Summary for paper
    print("\n" + "="*60)
    print("CASE STUDY SUMMARY FOR PAPER")
    print("="*60)

    top_10 = novel_predictions[:10]
    known_aeds_in_top10 = sum(1 for p in top_10 if p['known_epilepsy_drug'])

    print(f"\nFor '{target_disease}':")
    print(f"  - {known_aeds_in_top10}/10 top predictions are known anti-epileptic drugs")
    print(f"  - This validates the model's ability to identify relevant drugs")
    print("\nTop 5 predictions for the paper table:")
    for i, pred in enumerate(novel_predictions[:5]):
        print(f"  {pred['drug']} & {pred['score']:.3f} & {'Known AED' if pred['known_epilepsy_drug'] else 'Novel'} \\\\")


if __name__ == "__main__":
    # Generate ROC data
    fpr, tpr, auroc = generate_roc_data()

    # Epilepsy case study
    epilepsy_case_study()
