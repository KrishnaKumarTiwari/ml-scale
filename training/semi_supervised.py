"""Semi-supervised learning with pseudo-labeling."""
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional
from tqdm import tqdm
from torch.utils.data import DataLoader

from data.dataset import FraudDetectionDataset


class PseudoLabeler:
    """Pseudo-labeling for semi-supervised learning."""

    def __init__(
        self,
        model: nn.Module,
        confidence_threshold_high: float = 0.9,
        confidence_threshold_low: float = 0.1,
        device: str = 'cuda'
    ):
        """
        Args:
            model: Trained model for generating predictions
            confidence_threshold_high: Threshold for fraud (>= this is fraud)
            confidence_threshold_low: Threshold for legitimate (<= this is legitimate)
            device: Device to run inference on
        """
        self.model = model
        self.threshold_high = confidence_threshold_high
        self.threshold_low = confidence_threshold_low
        self.device = device

    @torch.no_grad()
    def generate_pseudo_labels(
        self,
        dataset: FraudDetectionDataset,
        batch_size: int = 1024
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Generate pseudo-labels for unlabeled data.

        Args:
            dataset: Dataset with unlabeled samples
            batch_size: Batch size for inference

        Returns:
            (pseudo_labels, confidence_mask, num_pseudo_labeled)
            - pseudo_labels: (N,) array of pseudo-labels
            - confidence_mask: (N,) boolean array of high-confidence predictions
            - num_pseudo_labeled: Number of samples that got pseudo-labeled
        """
        self.model.eval()
        self.model.to(self.device)

        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        all_probs = []

        for features, _, _ in tqdm(dataloader, desc="Generating pseudo-labels"):
            features = features.to(self.device)
            logits = self.model(features)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs.extend(probs)

        all_probs = np.array(all_probs)

        # High confidence predictions
        high_conf_fraud = all_probs >= self.threshold_high
        high_conf_legit = all_probs <= self.threshold_low
        confidence_mask = high_conf_fraud | high_conf_legit

        # Assign pseudo-labels
        pseudo_labels = np.zeros(len(all_probs), dtype=np.float32)
        pseudo_labels[high_conf_fraud] = 1.0
        pseudo_labels[high_conf_legit] = 0.0

        num_pseudo_labeled = confidence_mask.sum()

        return pseudo_labels, confidence_mask, num_pseudo_labeled

    def add_pseudo_labels_to_dataset(
        self,
        dataset: FraudDetectionDataset,
        batch_size: int = 1024
    ) -> FraudDetectionDataset:
        """
        Add pseudo-labels to unlabeled samples in dataset.

        Args:
            dataset: Original dataset with labeled and unlabeled samples
            batch_size: Batch size for inference

        Returns:
            New dataset with pseudo-labels added
        """
        # Get unlabeled samples
        unlabeled_mask = ~dataset.is_labeled.numpy()

        if unlabeled_mask.sum() == 0:
            return dataset

        unlabeled_dataset = dataset.get_unlabeled_subset()

        # Generate pseudo-labels
        pseudo_labels, confidence_mask, num_pseudo = self.generate_pseudo_labels(
            unlabeled_dataset,
            batch_size
        )

        print(f"Generated {num_pseudo} pseudo-labels ({num_pseudo / len(unlabeled_dataset) * 100:.2f}% of unlabeled data)")
        print(f"  - Fraud: {(pseudo_labels[confidence_mask] == 1).sum()}")
        print(f"  - Legitimate: {(pseudo_labels[confidence_mask] == 0).sum()}")

        # Create new labels array
        new_labels = dataset.labels.numpy().copy()
        new_is_labeled = dataset.is_labeled.numpy().copy()

        # Update with pseudo-labels
        unlabeled_indices = np.where(unlabeled_mask)[0]
        high_conf_indices = unlabeled_indices[confidence_mask]

        new_labels[high_conf_indices] = pseudo_labels[confidence_mask]
        new_is_labeled[high_conf_indices] = True

        return FraudDetectionDataset(
            features=dataset.features.numpy(),
            labels=new_labels,
            is_labeled=new_is_labeled
        )


class SemiSupervisedTrainer:
    """Trainer for semi-supervised learning with iterative pseudo-labeling."""

    def __init__(
        self,
        model: nn.Module,
        train_fn,
        confidence_threshold_high: float = 0.9,
        confidence_threshold_low: float = 0.1,
        num_iterations: int = 3,
        device: str = 'cuda'
    ):
        """
        Args:
            model: Model to train
            train_fn: Training function that takes (model, dataset) and returns trained model
            confidence_threshold_high: High confidence threshold
            confidence_threshold_low: Low confidence threshold
            num_iterations: Number of pseudo-labeling iterations
            device: Device to run on
        """
        self.model = model
        self.train_fn = train_fn
        self.threshold_high = confidence_threshold_high
        self.threshold_low = confidence_threshold_low
        self.num_iterations = num_iterations
        self.device = device

    def train(
        self,
        initial_dataset: FraudDetectionDataset
    ) -> nn.Module:
        """
        Train model with iterative pseudo-labeling.

        Args:
            initial_dataset: Initial dataset with partial labels

        Returns:
            Trained model
        """
        dataset = initial_dataset

        for iteration in range(self.num_iterations):
            print(f"\n{'=' * 60}")
            print(f"Semi-supervised iteration {iteration + 1}/{self.num_iterations}")
            print(f"{'=' * 60}")

            # Get labeled subset for this iteration
            labeled_data = dataset.get_labeled_subset()
            print(f"Training on {len(labeled_data)} labeled samples")

            # Train model on current labeled data
            self.model = self.train_fn(self.model, labeled_data)

            # Don't generate pseudo-labels in last iteration
            if iteration < self.num_iterations - 1:
                # Generate pseudo-labels
                pseudo_labeler = PseudoLabeler(
                    self.model,
                    self.threshold_high,
                    self.threshold_low,
                    self.device
                )

                dataset = pseudo_labeler.add_pseudo_labels_to_dataset(dataset)

        return self.model
