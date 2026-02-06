"""Custom loss functions for fraud detection."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Useful for fraud detection where fraud is rare.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Args:
            alpha: Weighting factor for positive class
            gamma: Focusing parameter (higher = more focus on hard examples)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (N, 1) predicted logits
            targets: (N, 1) ground truth labels (0 or 1)

        Returns:
            Focal loss value
        """
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class WeightedBCELoss(nn.Module):
    """Binary cross-entropy with class weighting."""

    def __init__(self, pos_weight: float = 10.0):
        """
        Args:
            pos_weight: Weight for positive class (fraud)
        """
        super().__init__()
        self.pos_weight = torch.tensor([pos_weight])

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (N, 1) predicted logits
            targets: (N, 1) ground truth labels

        Returns:
            Weighted BCE loss
        """
        return F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight.to(logits.device)
        )


class SemiSupervisedLoss(nn.Module):
    """
    Combined loss for semi-supervised learning.

    Total loss = supervised_loss + lambda * unsupervised_loss
    """

    def __init__(
        self,
        supervised_loss: nn.Module = None,
        lambda_u: float = 1.0,
        confidence_threshold: float = 0.95
    ):
        """
        Args:
            supervised_loss: Loss function for labeled data
            lambda_u: Weight for unsupervised loss
            confidence_threshold: Confidence threshold for pseudo-labels
        """
        super().__init__()
        self.supervised_loss = supervised_loss or nn.BCEWithLogitsLoss()
        self.lambda_u = lambda_u
        self.confidence_threshold = confidence_threshold

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        is_labeled: torch.Tensor
    ) -> tuple:
        """
        Args:
            logits: (N, 1) predicted logits
            targets: (N, 1) labels (may contain pseudo-labels)
            is_labeled: (N,) boolean mask for labeled samples

        Returns:
            (total_loss, supervised_loss, unsupervised_loss)
        """
        # Supervised loss on labeled data
        if is_labeled.sum() > 0:
            labeled_logits = logits[is_labeled]
            labeled_targets = targets[is_labeled]
            supervised_loss = self.supervised_loss(labeled_logits, labeled_targets)
        else:
            supervised_loss = torch.tensor(0.0, device=logits.device)

        # Unsupervised loss on unlabeled data with high-confidence predictions
        if (~is_labeled).sum() > 0:
            unlabeled_logits = logits[~is_labeled]
            probs = torch.sigmoid(unlabeled_logits)

            # High confidence predictions
            high_conf_mask = (probs > self.confidence_threshold) | (probs < (1 - self.confidence_threshold))

            if high_conf_mask.sum() > 0:
                pseudo_labels = (probs > 0.5).float()
                unsupervised_loss = F.binary_cross_entropy_with_logits(
                    unlabeled_logits[high_conf_mask],
                    pseudo_labels[high_conf_mask]
                )
            else:
                unsupervised_loss = torch.tensor(0.0, device=logits.device)
        else:
            unsupervised_loss = torch.tensor(0.0, device=logits.device)

        total_loss = supervised_loss + self.lambda_u * unsupervised_loss

        return total_loss, supervised_loss, unsupervised_loss


def create_loss_function(
    loss_type: str = 'bce',
    pos_weight: float = 10.0,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0
) -> nn.Module:
    """
    Factory function to create loss functions.

    Args:
        loss_type: 'bce', 'weighted_bce', or 'focal'
        pos_weight: Weight for positive class (for weighted BCE)
        focal_alpha: Alpha parameter for focal loss
        focal_gamma: Gamma parameter for focal loss

    Returns:
        Loss function module
    """
    if loss_type == 'bce':
        return nn.BCEWithLogitsLoss()
    elif loss_type == 'weighted_bce':
        return WeightedBCELoss(pos_weight=pos_weight)
    elif loss_type == 'focal':
        return FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
