"""Main training script for fraud detection model."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    SummaryWriter = None
    TENSORBOARD_AVAILABLE = False
import numpy as np
from pathlib import Path
from tqdm import tqdm
import yaml
from typing import Optional, Dict, Any
import argparse

from models import create_model
from data import FraudDetectionDataset, create_data_loader, generate_synthetic_data
from features import FraudFeatureSchema
from training.loss import create_loss_function
from training.semi_supervised import SemiSupervisedTrainer


class FraudDetectionTrainer:
    """Trainer for fraud detection model."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        loss_fn: nn.Module = None,
        optimizer: optim.Optimizer = None,
        device: str = 'cuda',
        checkpoint_dir: str = './checkpoints',
        log_dir: str = './logs'
    ):
        """
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            loss_fn: Loss function
            optimizer: Optimizer
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for TensorBoard logs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn or nn.BCEWithLogitsLoss()
        self.optimizer = optimizer or optim.AdamW(model.parameters(), lr=1e-3)
        self.device = device

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(log_dir)
        else:
            self.writer = None
            print("Warning: TensorBoard not available, logging disabled")
        self.global_step = 0
        self.best_val_loss = float('inf')

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0.0
        num_batches = 0
        num_samples = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for features, labels, is_labeled in pbar:
            features = features.to(self.device)
            labels = labels.unsqueeze(1).to(self.device)
            is_labeled = is_labeled.to(self.device)

            # Only train on labeled samples
            if is_labeled.sum() == 0:
                continue

            labeled_features = features[is_labeled]
            labeled_targets = labels[is_labeled]

            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(labeled_features)
            loss = self.loss_fn(logits, labeled_targets)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Metrics
            total_loss += loss.item()
            num_batches += 1
            num_samples += len(labeled_features)

            # Logging
            if self.writer:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
            self.global_step += 1

            pbar.set_postfix({'loss': f'{total_loss / num_batches:.4f}'})

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        return {
            'loss': avg_loss,
            'num_samples': num_samples
        }

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate model."""
        if self.val_loader is None:
            return {}

        self.model.eval()

        total_loss = 0.0
        all_preds = []
        all_targets = []
        num_batches = 0

        for features, labels, is_labeled in tqdm(self.val_loader, desc="Validation"):
            features = features.to(self.device)
            labels = labels.unsqueeze(1).to(self.device)
            is_labeled = is_labeled.to(self.device)

            # Only evaluate on labeled samples
            if is_labeled.sum() == 0:
                continue

            labeled_features = features[is_labeled]
            labeled_targets = labels[is_labeled]

            # Forward pass
            logits = self.model(labeled_features)
            loss = self.loss_fn(logits, labeled_targets)

            # Metrics
            total_loss += loss.item()
            num_batches += 1

            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(probs.flatten())
            all_targets.extend(labeled_targets.cpu().numpy().flatten())

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        # Calculate metrics
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)

        pred_labels = (all_preds > 0.5).astype(int)
        accuracy = (pred_labels == all_targets).mean()

        # Log metrics
        if self.writer:
            self.writer.add_scalar('val/loss', avg_loss, epoch)
            self.writer.add_scalar('val/accuracy', accuracy, epoch)

        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'global_step': self.global_step
        }

        # Save latest checkpoint
        checkpoint_path = self.checkpoint_dir / 'latest_checkpoint.pt'
        torch.save(checkpoint, checkpoint_path)

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pt'
            torch.save(checkpoint, best_path)
            print(f"Saved best model to {best_path}")

    def train(
        self,
        num_epochs: int,
        early_stopping_patience: int = 5
    ):
        """
        Train model.

        Args:
            num_epochs: Number of epochs to train
            early_stopping_patience: Stop if no improvement for this many epochs
        """
        patience_counter = 0

        for epoch in range(1, num_epochs + 1):
            print(f"\n{'=' * 60}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'=' * 60}")

            # Train
            train_metrics = self.train_epoch(epoch)
            print(f"Train loss: {train_metrics['loss']:.4f}")

            # Validate
            val_metrics = self.validate(epoch)
            if val_metrics:
                print(f"Val loss: {val_metrics['loss']:.4f}, Accuracy: {val_metrics['accuracy']:.4f}")

                # Check for improvement
                val_loss = val_metrics['loss']
                is_best = val_loss < self.best_val_loss

                if is_best:
                    self.best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1

                self.save_checkpoint(epoch, val_metrics, is_best)

                # Early stopping
                if patience_counter >= early_stopping_patience:
                    print(f"\nEarly stopping triggered after {epoch} epochs")
                    break
            else:
                self.save_checkpoint(epoch, train_metrics, False)

        if self.writer:
            self.writer.close()
        print("\nTraining complete!")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train fraud detection model")
    parser.add_argument('--config', type=str, default='config/training_config.yaml', help='Path to config file')
    parser.add_argument('--data-path', type=str, default=None, help='Path to training data')
    parser.add_argument('--synthetic', action='store_true', help='Use synthetic data')
    parser.add_argument('--device', type=str, default='cuda', help='Device to train on')
    parser.add_argument('--semi-supervised', action='store_true', help='Use semi-supervised learning')
    args = parser.parse_args()

    # Load config
    if Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        print("Config file not found, using defaults")
        config = {
            'model': {
                'type': 'lightweight',
                'embed_dim': 16,
                'mlp_dims': [256, 128],
                'dropout': 0.1
            },
            'training': {
                'batch_size': 256,
                'num_epochs': 10,
                'learning_rate': 1e-3,
                'weight_decay': 1e-5,
                'early_stopping_patience': 5
            },
            'loss': {
                'type': 'weighted_bce',
                'pos_weight': 10.0
            }
        }

    # Get feature schema
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()

    # Create model
    print("Creating model...")
    model = create_model(
        field_dims=field_dims,
        model_type=config['model']['type'],
        embed_dim=config['model']['embed_dim'],
        mlp_dims=config['model']['mlp_dims'],
        dropout=config['model']['dropout']
    )

    model_info = model.get_model_size()
    print(f"Model parameters: {model_info['total_params']:,}")
    print(f"Model size: {model_info['size_mb']:.2f} MB")

    # Load or generate data
    print("\nLoading data...")
    if args.synthetic or args.data_path is None:
        print("Generating synthetic data...")
        full_dataset = generate_synthetic_data(
            num_samples=100000,
            num_fields=len(field_dims),
            fraud_rate=0.05,
            labeled_rate=0.3
        )
    else:
        full_dataset = FraudDetectionDataset.from_csv(
            args.data_path,
            feature_columns=[f"f{i}" for i in range(len(field_dims))],
            label_column='is_fraud',
            is_labeled_column='is_labeled'
        )

    # Split data
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Create data loaders
    train_loader = create_data_loader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True
    )
    val_loader = create_data_loader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False
    )

    # Create loss function
    loss_fn = create_loss_function(
        loss_type=config['loss']['type'],
        pos_weight=config['loss'].get('pos_weight', 10.0)
    )

    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )

    # Train
    if args.semi_supervised:
        print("\nUsing semi-supervised learning...")

        def train_fn(model, dataset):
            loader = create_data_loader(dataset, batch_size=config['training']['batch_size'])
            trainer = FraudDetectionTrainer(
                model, loader, val_loader, loss_fn, optimizer, args.device
            )
            trainer.train(num_epochs=config['training']['num_epochs'])
            return trainer.model

        semi_trainer = SemiSupervisedTrainer(
            model, train_fn, device=args.device
        )
        model = semi_trainer.train(full_dataset)
    else:
        print("\nUsing supervised learning...")
        trainer = FraudDetectionTrainer(
            model,
            train_loader,
            val_loader,
            loss_fn,
            optimizer,
            args.device
        )
        trainer.train(
            num_epochs=config['training']['num_epochs'],
            early_stopping_patience=config['training']['early_stopping_patience']
        )


if __name__ == '__main__':
    main()
