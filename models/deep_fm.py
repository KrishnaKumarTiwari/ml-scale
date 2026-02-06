"""Deep FM model for fraud detection."""
import torch
import torch.nn as nn
from typing import List, Optional
from .layers import FeaturesEmbedding, FactorizationMachine, FeaturesLinear, MultiLayerPerceptron


class LightweightDeepFM(nn.Module):
    """
    Lightweight Deep FM model optimized for low-latency inference.

    Architecture:
        - Linear: First-order feature interactions
        - FM: Second-order feature interactions
        - Deep: Multi-layer perceptron for high-order interactions
        - Output: Single fraud probability score
    """

    def __init__(
        self,
        field_dims: List[int],
        embed_dim: int = 16,
        mlp_dims: List[int] = [256, 128],
        dropout: float = 0.1,
        batch_norm: bool = True
    ):
        """
        Args:
            field_dims: List of feature dimensions for each field
            embed_dim: Embedding dimension (keep small for speed: 8-16)
            mlp_dims: MLP hidden dimensions (keep shallow: 2-3 layers)
            dropout: Dropout rate (only used during training)
            batch_norm: Use batch normalization in MLP
        """
        super().__init__()

        self.field_dims = field_dims
        self.embed_dim = embed_dim
        self.num_fields = len(field_dims)

        # First-order: Linear component
        self.linear = FeaturesLinear(field_dims, output_dim=1)

        # Second-order: FM component
        self.embedding = FeaturesEmbedding(field_dims, embed_dim)
        self.fm = FactorizationMachine(reduce_sum=True)

        # High-order: Deep component (MLP)
        self.mlp = MultiLayerPerceptron(
            input_dim=self.num_fields * embed_dim,
            hidden_dims=mlp_dims + [1],
            dropout=dropout,
            batch_norm=batch_norm
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (batch_size, num_fields) - feature indices

        Returns:
            (batch_size, 1) - fraud probability logits
        """
        # First-order: Linear term
        linear_out = self.linear(x)

        # Get embeddings for FM and Deep components
        embed_x = self.embedding(x)

        # Second-order: FM interactions
        fm_out = self.fm(embed_x)

        # High-order: Deep component
        deep_in = embed_x.view(x.size(0), -1)
        deep_out = self.mlp(deep_in)

        # Combine all components
        logits = linear_out + fm_out + deep_out

        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get fraud probability.

        Args:
            x: (batch_size, num_fields) - feature indices

        Returns:
            (batch_size, 1) - fraud probability [0, 1]
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)

    def get_model_size(self) -> dict:
        """Get model size information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # Estimate size in MB (float32 = 4 bytes)
        size_mb = (total_params * 4) / (1024 ** 2)

        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'size_mb': size_mb
        }

    def set_inference_mode(self):
        """Optimize model for inference (disable dropout, set eval mode)."""
        self.eval()
        # Disable dropout
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0


class CompactDeepFM(LightweightDeepFM):
    """
    Ultra-compact Deep FM variant for maximum speed.
    Uses even smaller embeddings and shallower MLP.
    """

    def __init__(
        self,
        field_dims: List[int],
        embed_dim: int = 8,
        mlp_dims: List[int] = [128],
        dropout: float = 0.1
    ):
        super().__init__(
            field_dims=field_dims,
            embed_dim=embed_dim,
            mlp_dims=mlp_dims,
            dropout=dropout,
            batch_norm=False  # Disable batch norm for speed
        )


def create_model(
    field_dims: List[int],
    model_type: str = "lightweight",
    **kwargs
) -> nn.Module:
    """
    Factory function to create Deep FM models.

    Args:
        field_dims: List of feature dimensions
        model_type: "lightweight" or "compact"
        **kwargs: Additional model arguments

    Returns:
        Deep FM model instance
    """
    if model_type == "lightweight":
        return LightweightDeepFM(field_dims, **kwargs)
    elif model_type == "compact":
        return CompactDeepFM(field_dims, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
