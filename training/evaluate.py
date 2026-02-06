"""Model evaluation script."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, roc_curve,
    confusion_matrix, classification_report, average_precision_score
)
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Tuple
import argparse

from models import create_model
from data import FraudDetectionDataset, create_data_loader
from features import FraudFeatureSchema


class ModelEvaluator:
    """Evaluate fraud detection model."""

    def __init__(self, model: nn.Module, device: str = 'cuda'):
        """
        Args:
            model: Trained model
            device: Device to run evaluation on
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def predict(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get predictions and ground truth.

        Args:
            dataloader: DataLoader with test data

        Returns:
            (predictions, targets) - probabilities and ground truth labels
        """
        all_preds = []
        all_targets = []

        for features, labels, is_labeled in dataloader:
            features = features.to(self.device)

            # Get predictions
            logits = self.model(features)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()

            all_preds.extend(probs)
            all_targets.extend(labels.numpy())

        return np.array(all_preds), np.array(all_targets)

    def evaluate(self, dataloader: DataLoader, threshold: float = 0.5) -> Dict:
        """
        Evaluate model on test set.

        Args:
            dataloader: DataLoader with test data
            threshold: Classification threshold

        Returns:
            Dictionary with evaluation metrics
        """
        predictions, targets = self.predict(dataloader)

        # Binary predictions
        pred_labels = (predictions >= threshold).astype(int)

        # Calculate metrics
        metrics = {}

        # AUC-ROC
        metrics['auc_roc'] = roc_auc_score(targets, predictions)

        # Average Precision
        metrics['avg_precision'] = average_precision_score(targets, predictions)

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(targets, pred_labels).ravel()
        metrics['true_negative'] = int(tn)
        metrics['false_positive'] = int(fp)
        metrics['false_negative'] = int(fn)
        metrics['true_positive'] = int(tp)

        # Precision, Recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1_score'] = f1

        # Accuracy
        metrics['accuracy'] = (tp + tn) / (tp + tn + fp + fn)

        # False Positive Rate
        metrics['fpr'] = fp / (fp + tn) if (fp + tn) > 0 else 0

        # False Negative Rate
        metrics['fnr'] = fn / (fn + tp) if (fn + tp) > 0 else 0

        # Precision at 95% recall
        precisions, recalls, thresholds = precision_recall_curve(targets, predictions)
        idx = np.argmin(np.abs(recalls - 0.95))
        metrics['precision_at_95_recall'] = precisions[idx]

        return metrics

    def plot_roc_curve(self, dataloader: DataLoader, save_path: str = None):
        """Plot ROC curve."""
        predictions, targets = self.predict(dataloader)

        fpr, tpr, thresholds = roc_curve(targets, predictions)
        auc = roc_auc_score(targets, predictions)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Fraud Detection')
        plt.legend()
        plt.grid(True)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_precision_recall_curve(self, dataloader: DataLoader, save_path: str = None):
        """Plot Precision-Recall curve."""
        predictions, targets = self.predict(dataloader)

        precision, recall, thresholds = precision_recall_curve(targets, predictions)
        avg_precision = average_precision_score(targets, predictions)

        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, label=f'PR Curve (AP = {avg_precision:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve - Fraud Detection')
        plt.legend()
        plt.grid(True)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR curve saved to {save_path}")
        else:
            plt.show()

        plt.close()

    def print_evaluation_report(self, metrics: Dict):
        """Print formatted evaluation report."""
        print("\n" + "=" * 60)
        print("MODEL EVALUATION REPORT")
        print("=" * 60)

        print(f"\nOverall Metrics:")
        print(f"  AUC-ROC:           {metrics['auc_roc']:.4f}")
        print(f"  Average Precision: {metrics['avg_precision']:.4f}")
        print(f"  Accuracy:          {metrics['accuracy']:.4f}")
        print(f"  F1 Score:          {metrics['f1_score']:.4f}")

        print(f"\nConfusion Matrix:")
        print(f"  True Negatives:  {metrics['true_negative']:,}")
        print(f"  False Positives: {metrics['false_positive']:,}")
        print(f"  False Negatives: {metrics['false_negative']:,}")
        print(f"  True Positives:  {metrics['true_positive']:,}")

        print(f"\nClassification Metrics:")
        print(f"  Precision:         {metrics['precision']:.4f}")
        print(f"  Recall:            {metrics['recall']:.4f}")
        print(f"  FPR:               {metrics['fpr']:.4f}")
        print(f"  FNR:               {metrics['fnr']:.4f}")

        print(f"\nKey Metric:")
        print(f"  Precision @ 95% Recall: {metrics['precision_at_95_recall']:.4f}")

        print("\n" + "=" * 60)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate fraud detection model")
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data-path', type=str, required=True, help='Path to test data')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run on')
    parser.add_argument('--threshold', type=float, default=0.5, help='Classification threshold')
    parser.add_argument('--output-dir', type=str, default='./evaluation', help='Output directory for plots')
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print("Loading model...")
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()

    model = create_model(field_dims=field_dims, model_type='lightweight')

    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")

    # Load test data
    print("\nLoading test data...")
    test_dataset = FraudDetectionDataset.from_csv(
        args.data_path,
        feature_columns=[f"f{i}" for i in range(len(field_dims))],
        label_column='is_fraud'
    )

    test_loader = create_data_loader(
        test_dataset,
        batch_size=1024,
        shuffle=False
    )

    print(f"Test samples: {len(test_dataset)}")

    # Evaluate
    print("\nEvaluating model...")
    evaluator = ModelEvaluator(model, args.device)

    metrics = evaluator.evaluate(test_loader, threshold=args.threshold)
    evaluator.print_evaluation_report(metrics)

    # Plot curves
    print("\nGenerating plots...")
    evaluator.plot_roc_curve(test_loader, save_path=output_dir / 'roc_curve.png')
    evaluator.plot_precision_recall_curve(test_loader, save_path=output_dir / 'pr_curve.png')

    print(f"\nEvaluation complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()
