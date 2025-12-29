"""
Data loading utilities for drug-disease association prediction.

Datasets:
- Fdataset: 593 drugs, 313 diseases, 1,933 associations (Gottlieb et al.)
- Cdataset: 663 drugs, 409 diseases, 2,532 associations (Luo et al.)
- SCMFDD: 269 drugs, 598 diseases, 18,416 associations (with features)
- LINCS L1000: Gene expression profiles for ~1,826 drugs
"""

import os
import numpy as np
import pandas as pd
import scipy.io as sio
from typing import Dict, Tuple, Optional, List
from sklearn.model_selection import KFold
from pathlib import Path


class DrugDiseaseDataset:
    """Load and process drug-disease association datasets."""

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.scmfdd_path = self.data_dir / "SCMFDD" / "SCMFDD_Dataset.mat"
        self.gipae_path = self.data_dir / "GIPAE"

    def load_scmfdd(self) -> Dict[str, np.ndarray]:
        """
        Load SCMFDD dataset with features.

        Returns:
            Dictionary containing:
            - drug_disease_matrix: (n_drugs, n_diseases) association matrix
            - drug_features: (n_drugs, n_features) drug feature matrix
            - disease_similarity: (n_diseases, n_diseases) disease similarity
            - drug_names: list of drug identifiers
            - disease_names: list of disease identifiers
        """
        mat_data = sio.loadmat(str(self.scmfdd_path))

        # Extract association matrix
        assoc_matrix = mat_data['drug_disease_association_matrix'].astype(np.float32)

        # Extract drug features (concatenate multiple feature types)
        drug_features = np.hstack([
            mat_data['structure_feature_matrix'],      # 881 features
            mat_data['target_feature_matrix'],         # 529 features
            mat_data['enzyme_feature_matrix'],         # 108 features
            mat_data['pathway_feature_matrix'],        # 258 features
        ]).astype(np.float32)

        # Extract similarity matrices
        disease_sim = mat_data['normalized_dis_similairty_matrix'].astype(np.float32)

        # Extract names
        drug_names = [str(x[0][0]) for x in mat_data['chemical_list']]
        disease_names = [str(x[0][0]) for x in mat_data['disease_list']]

        return {
            'drug_disease_matrix': assoc_matrix,
            'drug_features': drug_features,
            'disease_similarity': disease_sim,
            'drug_names': drug_names,
            'disease_names': disease_names,
            'n_drugs': len(drug_names),
            'n_diseases': len(disease_names),
            'n_associations': int(assoc_matrix.sum()),
        }

    def load_fdataset(self) -> pd.DataFrame:
        """Load Fdataset drug-disease associations."""
        df = pd.read_csv(self.gipae_path / "drug-disease-whole.csv", header=None)
        df.columns = ['drug', 'disease']
        return df

    def load_cdataset(self) -> pd.DataFrame:
        """Load Cdataset drug-disease associations."""
        df = pd.read_csv(self.gipae_path / "c-drug-disease-whole.csv", header=None)
        df.columns = ['drug', 'disease']
        return df

    def get_cv_splits(
        self,
        data: Dict,
        n_folds: int = 10,
        random_state: int = 42
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate cross-validation splits for drug-disease pairs.

        Args:
            data: Dataset dictionary from load_scmfdd()
            n_folds: Number of CV folds
            random_state: Random seed

        Returns:
            List of (train_indices, test_indices) tuples
        """
        assoc_matrix = data['drug_disease_matrix']

        # Get positive pairs
        pos_pairs = np.argwhere(assoc_matrix == 1)

        # Create CV splits
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

        splits = []
        for train_idx, test_idx in kf.split(pos_pairs):
            splits.append((pos_pairs[train_idx], pos_pairs[test_idx]))

        return splits


class BenchmarkDataLoader:
    """
    Load Fdataset and Cdataset - the standard benchmarks for drug-disease association.

    Fdataset: 593 drugs, 313 diseases, 1,933 associations (Gottlieb et al., 2011)
    Cdataset: 663 drugs, 409 diseases, 2,532 associations (Luo et al., 2016)
    """

    def __init__(self, data_dir: str = "data/raw/GIPAE"):
        self.data_dir = Path(data_dir)

    def load_fdataset(self) -> Dict:
        """Load Fdataset with disease similarity."""
        return self._load_dataset(
            assoc_file="drug-disease-whole.csv",
            sim_file="diseaseSimilarity.txt",
            dataset_name="Fdataset"
        )

    def load_cdataset(self) -> Dict:
        """Load Cdataset with disease similarity."""
        return self._load_dataset(
            assoc_file="c-drug-disease-whole.csv",
            sim_file="CdiseaseSimilarity.txt",
            dataset_name="Cdataset"
        )

    def _load_dataset(self, assoc_file: str, sim_file: str, dataset_name: str) -> Dict:
        """Load a benchmark dataset."""
        # Load associations
        assoc_path = self.data_dir / assoc_file
        associations = pd.read_csv(assoc_path, header=None, names=['drug', 'disease'])

        # Get unique drugs and diseases from association file
        drugs = associations['drug'].str.strip().unique().tolist()
        diseases = associations['disease'].str.strip().unique().tolist()

        drug_to_idx = {d: i for i, d in enumerate(drugs)}
        disease_to_idx = {d: i for i, d in enumerate(diseases)}

        n_drugs = len(drugs)
        n_diseases = len(diseases)

        # Create association matrix
        assoc_matrix = np.zeros((n_drugs, n_diseases), dtype=np.float32)
        for _, row in associations.iterrows():
            drug = row['drug'].strip()
            disease = row['disease'].strip()
            assoc_matrix[drug_to_idx[drug], disease_to_idx[disease]] = 1

        # Compute drug features using Gaussian Interaction Profile (GIP) kernel
        drug_features = self._compute_gip_features(assoc_matrix)

        # Compute disease features using GIP on transposed association matrix
        # This is the standard approach when disease names don't match similarity matrix IDs
        disease_features = self._compute_gip_features(assoc_matrix.T)

        return {
            'drug_disease_matrix': assoc_matrix,
            'drug_features': drug_features,
            'disease_similarity': disease_features,  # Using GIP-based disease similarity
            'drug_names': drugs,
            'disease_names': diseases,
            'n_drugs': n_drugs,
            'n_diseases': n_diseases,
            'n_associations': int(assoc_matrix.sum()),
            'dataset_name': dataset_name
        }

    def _compute_gip_features(self, assoc_matrix: np.ndarray) -> np.ndarray:
        """
        Compute Gaussian Interaction Profile (GIP) kernel for drugs.

        GIP is the standard feature representation used in drug repositioning papers.
        For each drug, the GIP similarity to all other drugs is computed based on
        their association patterns.
        """
        n_drugs = assoc_matrix.shape[0]

        # Compute bandwidth parameter
        gamma = 1.0 / (np.mean(np.sum(assoc_matrix ** 2, axis=1)) + 1e-8)

        # Compute pairwise GIP similarities
        gip_matrix = np.zeros((n_drugs, n_drugs), dtype=np.float32)
        for i in range(n_drugs):
            for j in range(n_drugs):
                diff = assoc_matrix[i] - assoc_matrix[j]
                gip_matrix[i, j] = np.exp(-gamma * np.sum(diff ** 2))

        return gip_matrix


class DeepDRLoader:
    """Load deepDR benchmark dataset for fair comparison."""

    def __init__(self, data_dir: str = "data/raw/deepDR"):
        self.data_dir = Path(data_dir)
        self.dataset_dir = self.data_dir / "dataset"
        self.ppmi_dir = self.data_dir / "PPMI"

    def load_drug_disease_matrix(self) -> np.ndarray:
        """Load drug-disease association matrix."""
        path = self.dataset_dir / "drugDisease.txt"
        matrix = np.loadtxt(path)
        return matrix.astype(np.float32)

    def load_drug_networks(self) -> Dict[str, np.ndarray]:
        """Load all 10 drug-related networks."""
        networks = {}
        network_files = [
            'drugdrug.txt',
            'drugProtein.txt',
            'drugsideEffect.txt',
            'drugsimBPnet.txt',
            'drugsimCCnet.txt',
            'drugsimChemicalnet.txt',
            'drugsimMetanet.txt',
            'drugsimMFnet.txt',
            'drugsimTherapeuticnet.txt',
            'drugsimWmnet.txt'
        ]
        for fname in network_files:
            path = self.dataset_dir / "drugNets" / fname
            if path.exists():
                name = fname.replace('.txt', '')
                networks[name] = np.loadtxt(path).astype(np.float32)
        return networks

    def load_ppmi_matrices(self) -> Dict[str, np.ndarray]:
        """Load pre-computed PPMI matrices for all networks."""
        ppmi = {}
        for path in self.ppmi_dir.glob("*.txt"):
            name = path.stem
            ppmi[name] = np.loadtxt(path).astype(np.float32)
        return ppmi

    def load_drug_features(self) -> np.ndarray:
        """Load pre-computed drug MDA features from deepDR.

        The file format is (n_drugs, n_features) = (1519, 1000)
        """
        path = self.data_dir / "drugmdaFeatures.txt"
        if path.exists():
            features = np.loadtxt(path).astype(np.float32)
            return features
        return None

    def load_dictionaries(self) -> Dict[str, List[str]]:
        """Load drug and disease name dictionaries."""
        drug_dict_path = self.dataset_dir / "drug_dict"
        disease_dict_path = self.dataset_dir / "disease_dict"

        drugs = []
        if drug_dict_path.exists():
            with open(drug_dict_path) as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        drugs.append(parts[1])

        diseases = []
        if disease_dict_path.exists():
            with open(disease_dict_path) as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        diseases.append(parts[1])

        return {'drugs': drugs, 'diseases': diseases}

    def prepare_data(self, use_precomputed_features: bool = True) -> Dict:
        """
        Prepare deepDR dataset for training.

        Args:
            use_precomputed_features: If True, use deepDR's pre-computed MDA features

        Returns:
            Dictionary with all data needed for training
        """
        # Load drug-disease associations
        assoc_matrix = self.load_drug_disease_matrix()
        n_drugs, n_diseases = assoc_matrix.shape

        # Load drug features
        if use_precomputed_features:
            drug_features = self.load_drug_features()
        else:
            # Concatenate all drug networks as features
            networks = self.load_drug_networks()
            drug_features = np.hstack(list(networks.values()))

        # Load dictionaries
        dicts = self.load_dictionaries()

        return {
            'drug_disease_matrix': assoc_matrix,
            'drug_features': drug_features,
            'n_drugs': n_drugs,
            'n_diseases': n_diseases,
            'n_associations': int(assoc_matrix.sum()),
            'drug_names': dicts['drugs'],
            'disease_names': dicts['diseases'],
        }


class LINCSLoader:
    """Load LINCS L1000 gene expression data."""

    def __init__(self, lincs_dir: str = "/Users/ravi.kondadadi/epilepsy_repurpose/lincs_phase2"):
        self.lincs_dir = Path(lincs_dir)
        self.parquet_path = self.lincs_dir / "level5_landmark.parquet"
        self.sig_info_path = self.lincs_dir / "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt"

    def load_gene_expression(self) -> pd.DataFrame:
        """Load gene expression profiles from parquet file."""
        df = pd.read_parquet(self.parquet_path)
        return df

    def load_signature_info(self) -> pd.DataFrame:
        """Load signature metadata."""
        df = pd.read_csv(self.sig_info_path, sep='\t')
        return df

    def get_drug_profiles(
        self,
        aggregate: str = 'mean'
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Get aggregated gene expression profiles per drug.

        Args:
            aggregate: Aggregation method ('mean', 'median')

        Returns:
            Tuple of (expression_matrix, gene_names)
        """
        # Load data
        expr_df = self.load_gene_expression()
        sig_info = self.load_signature_info()

        # Merge expression with signature info
        merged = expr_df.merge(
            sig_info[['sig_id', 'pert_iname', 'pert_type']],
            left_on='inst_id',
            right_on='sig_id',
            how='left'
        )

        # Filter to compound perturbations only
        compounds = merged[merged['pert_type'] == 'trt_cp']

        # Get gene columns
        gene_cols = [c for c in expr_df.columns if c != 'inst_id']

        # Aggregate by drug
        if aggregate == 'mean':
            drug_profiles = compounds.groupby('pert_iname')[gene_cols].mean()
        else:
            drug_profiles = compounds.groupby('pert_iname')[gene_cols].median()

        return drug_profiles, gene_cols


def create_negative_samples(
    assoc_matrix: np.ndarray,
    n_negatives: int = None,
    random_state: int = 42
) -> np.ndarray:
    """
    Create negative (non-associated) drug-disease pairs.

    Args:
        assoc_matrix: Binary association matrix
        n_negatives: Number of negatives per positive (None = all)
        random_state: Random seed

    Returns:
        Array of negative pair indices (n_neg, 2)
    """
    np.random.seed(random_state)

    # Get all zero entries
    neg_pairs = np.argwhere(assoc_matrix == 0)

    if n_negatives is not None:
        n_pos = int(assoc_matrix.sum())
        n_sample = min(n_negatives * n_pos, len(neg_pairs))
        idx = np.random.choice(len(neg_pairs), n_sample, replace=False)
        neg_pairs = neg_pairs[idx]

    return neg_pairs


def prepare_training_data(
    data: Dict,
    neg_ratio: int = 1,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare training data with positive and negative samples.

    Args:
        data: Dataset dictionary
        neg_ratio: Ratio of negatives to positives
        random_state: Random seed

    Returns:
        Tuple of (drug_indices, disease_indices, labels)
    """
    assoc_matrix = data['drug_disease_matrix']

    # Get positive pairs
    pos_pairs = np.argwhere(assoc_matrix == 1)
    pos_labels = np.ones(len(pos_pairs))

    # Get negative pairs
    neg_pairs = create_negative_samples(assoc_matrix, neg_ratio, random_state)
    neg_labels = np.zeros(len(neg_pairs))

    # Combine
    all_pairs = np.vstack([pos_pairs, neg_pairs])
    all_labels = np.concatenate([pos_labels, neg_labels])

    # Shuffle
    np.random.seed(random_state)
    perm = np.random.permutation(len(all_labels))

    return all_pairs[perm, 0], all_pairs[perm, 1], all_labels[perm]


if __name__ == "__main__":
    # Test data loading
    print("Testing data loaders...")

    # Load SCMFDD
    loader = DrugDiseaseDataset()
    data = loader.load_scmfdd()
    print(f"\nSCMFDD Dataset:")
    print(f"  Drugs: {data['n_drugs']}")
    print(f"  Diseases: {data['n_diseases']}")
    print(f"  Associations: {data['n_associations']}")
    print(f"  Drug features shape: {data['drug_features'].shape}")

    # Load LINCS
    lincs = LINCSLoader()
    drug_profiles, genes = lincs.get_drug_profiles()
    print(f"\nLINCS Drug Profiles:")
    print(f"  Drugs: {len(drug_profiles)}")
    print(f"  Genes: {len(genes)}")

    # Prepare training data
    drug_idx, disease_idx, labels = prepare_training_data(data)
    print(f"\nTraining Data:")
    print(f"  Total samples: {len(labels)}")
    print(f"  Positive: {int(labels.sum())}")
    print(f"  Negative: {int(len(labels) - labels.sum())}")
