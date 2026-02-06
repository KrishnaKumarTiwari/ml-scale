"""PyTorch dataset for fraud detection."""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any
from pathlib import Path


class FraudDetectionDataset(Dataset):
    """PyTorch dataset for fraud detection."""

    def __init__(
        self,
        features: np.ndarray,
        labels: Optional[np.ndarray] = None,
        is_labeled: Optional[np.ndarray] = None
    ):
        """
        Args:
            features: (N, num_fields) array of feature indices
            labels: (N,) array of labels (0/1) or None for unlabeled
            is_labeled: (N,) boolean array indicating which samples are labeled
        """
        self.features = torch.from_numpy(features).long()

        if labels is not None:
            self.labels = torch.from_numpy(labels).float()
        else:
            self.labels = torch.zeros(len(features), dtype=torch.float32)

        if is_labeled is not None:
            self.is_labeled = torch.from_numpy(is_labeled).bool()
        else:
            self.is_labeled = torch.ones(len(features), dtype=torch.bool) if labels is not None else torch.zeros(len(features), dtype=torch.bool)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            features: (num_fields,) tensor
            label: scalar tensor
            is_labeled: scalar boolean tensor
        """
        return self.features[idx], self.labels[idx], self.is_labeled[idx]

    @classmethod
    def from_csv(
        cls,
        csv_path: str,
        feature_columns: list,
        label_column: str = 'is_fraud',
        is_labeled_column: Optional[str] = None
    ):
        """
        Load dataset from CSV file.

        Args:
            csv_path: Path to CSV file
            feature_columns: List of feature column names
            label_column: Name of label column
            is_labeled_column: Name of column indicating if sample is labeled

        Returns:
            FraudDetectionDataset instance
        """
        df = pd.read_csv(csv_path)

        features = df[feature_columns].values.astype(np.int32)

        if label_column in df.columns:
            labels = df[label_column].values.astype(np.float32)
        else:
            labels = None

        if is_labeled_column and is_labeled_column in df.columns:
            is_labeled = df[is_labeled_column].values.astype(bool)
        else:
            is_labeled = None

        return cls(features, labels, is_labeled)

    @classmethod
    def from_arrays(
        cls,
        features: np.ndarray,
        labels: Optional[np.ndarray] = None,
        is_labeled: Optional[np.ndarray] = None
    ):
        """Create dataset from numpy arrays."""
        return cls(features, labels, is_labeled)

    def get_labeled_subset(self):
        """Get subset containing only labeled samples."""
        labeled_mask = self.is_labeled.numpy()
        return FraudDetectionDataset(
            features=self.features[labeled_mask].numpy(),
            labels=self.labels[labeled_mask].numpy(),
            is_labeled=np.ones(labeled_mask.sum(), dtype=bool)
        )

    def get_unlabeled_subset(self):
        """Get subset containing only unlabeled samples."""
        unlabeled_mask = ~self.is_labeled.numpy()
        return FraudDetectionDataset(
            features=self.features[unlabeled_mask].numpy(),
            labels=None,
            is_labeled=np.zeros(unlabeled_mask.sum(), dtype=bool)
        )


def create_data_loader(
    dataset: FraudDetectionDataset,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """
    Create DataLoader for fraud detection dataset.

    Args:
        dataset: FraudDetectionDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        pin_memory: Pin memory for faster GPU transfer

    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )


def generate_synthetic_data(
    num_samples: int = 10000,
    num_fields: int = 51,
    fraud_rate: float = 0.05,
    labeled_rate: float = 0.3,
    seed: int = 42
) -> FraudDetectionDataset:
    """
    Generate synthetic fraud detection data for testing.

    Args:
        num_samples: Number of samples to generate
        num_fields: Number of feature fields
        fraud_rate: Proportion of fraudulent samples
        labeled_rate: Proportion of labeled samples
        seed: Random seed

    Returns:
        FraudDetectionDataset with synthetic data
    """
    np.random.seed(seed)

    # Import here to avoid circular dependency
    from features import FraudFeatureSchema

    # Get actual field dimensions
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()

    # Generate random features respecting actual cardinalities
    features = np.zeros((num_samples, num_fields), dtype=np.int32)
    for i in range(num_fields):
        # Generate indices within valid range for each field
        max_val = min(field_dims[i] - 1, 100)  # Cap at 100 for reasonable values
        features[:, i] = np.random.randint(0, max_val + 1, size=num_samples)

    # Generate labels
    labels = (np.random.random(num_samples) < fraud_rate).astype(np.float32)

    # Mark which samples are labeled
    is_labeled = (np.random.random(num_samples) < labeled_rate).astype(bool)

    # Add some correlation between features and labels for fraud samples
    fraud_mask = labels == 1
    if fraud_mask.sum() > 0:
        # Make certain feature values more likely for fraud (within valid ranges)
        for i in range(min(10, num_fields)):
            max_val = min(field_dims[i] - 1, 100)
            if max_val >= 20:  # Only if there's enough range
                min_fraud_val = int(max_val * 0.8)
                features[fraud_mask, i] = np.random.randint(min_fraud_val, max_val + 1, size=fraud_mask.sum())

    return FraudDetectionDataset(features, labels, is_labeled)
