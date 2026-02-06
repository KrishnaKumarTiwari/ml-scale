"""Custom layers for Deep FM model."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class FeaturesEmbedding(nn.Module):
    """Embedding layer for sparse features with field-aware embeddings."""

    def __init__(self, field_dims: List[int], embed_dim: int):
        """
        Args:
            field_dims: List of feature dimensions for each field
            embed_dim: Embedding dimension
        """
        super().__init__()
        self.embedding = nn.Embedding(sum(field_dims), embed_dim)
        self.offsets = nn.Parameter(
            torch.tensor([0] + field_dims[:-1]).cumsum(0),
            requires_grad=False
        )
        nn.init.xavier_uniform_(self.embedding.weight.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, num_fields) - feature indices
        Returns:
            (batch_size, num_fields, embed_dim)
        """
        x = x + self.offsets.unsqueeze(0)
        return self.embedding(x)


class FactorizationMachine(nn.Module):
    """Factorization Machine for 2nd order feature interactions."""

    def __init__(self, reduce_sum: bool = True):
        """
        Args:
            reduce_sum: If True, output single value per sample
        """
        super().__init__()
        self.reduce_sum = reduce_sum

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, num_fields, embed_dim)
        Returns:
            (batch_size, 1) if reduce_sum else (batch_size, embed_dim)
        """
        # Sum of squares: (∑xi)²
        square_of_sum = torch.sum(x, dim=1) ** 2

        # Sum of square: ∑(xi²)
        sum_of_square = torch.sum(x ** 2, dim=1)

        # FM interaction: 0.5 * ((∑xi)² - ∑(xi²))
        ix = 0.5 * (square_of_sum - sum_of_square)

        if self.reduce_sum:
            ix = torch.sum(ix, dim=1, keepdim=True)

        return ix


class FeaturesLinear(nn.Module):
    """Linear layer for first-order features."""

    def __init__(self, field_dims: List[int], output_dim: int = 1):
        """
        Args:
            field_dims: List of feature dimensions for each field
            output_dim: Output dimension
        """
        super().__init__()
        self.fc = nn.Embedding(sum(field_dims), output_dim)
        self.bias = nn.Parameter(torch.zeros((output_dim,)))
        self.offsets = nn.Parameter(
            torch.tensor([0] + field_dims[:-1]).cumsum(0),
            requires_grad=False
        )
        nn.init.xavier_uniform_(self.fc.weight.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, num_fields)
        Returns:
            (batch_size, output_dim)
        """
        x = x + self.offsets.unsqueeze(0)
        return torch.sum(self.fc(x), dim=1) + self.bias


class MultiLayerPerceptron(nn.Module):
    """Multi-layer perceptron with batch normalization."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        dropout: float = 0.1,
        batch_norm: bool = True
    ):
        """
        Args:
            input_dim: Input dimension
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
            batch_norm: Whether to use batch normalization
        """
        super().__init__()
        layers = []

        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if batch_norm:
                layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim)
        Returns:
            (batch_size, hidden_dims[-1])
        """
        return self.mlp(x)
