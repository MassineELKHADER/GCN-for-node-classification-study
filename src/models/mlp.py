"""
MLP Baseline — no message passing, node features only.
Subcomponent 1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import BaseGNN


class MLP(BaseGNN):
    """
    Multi-Layer Perceptron that ignores graph structure entirely.
    Used as a lower-bound baseline to measure how much the graph topology helps.

    Args:
        in_channels:   Number of input features per node.
        hidden_dim:    Hidden layer size.
        num_classes:   Number of output classes.
        num_layers:    Total number of linear layers (including output).
        dropout:       Dropout probability.
    """

    def __init__(
        self,
        in_channels,
        hidden_dim,
        num_classes,
        num_layers=2,
        dropout=0.5,
    ):
        super().__init__()
        self.dropout = dropout

        dims = [in_channels] + [hidden_dim] * (num_layers - 1) + [num_classes]
        self.layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self.reset_parameters()

    def forward(self, x, edge_index):
        # edge_index is intentionally ignored
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()
