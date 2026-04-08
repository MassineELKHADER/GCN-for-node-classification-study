"""
Residual GCN — skip connections to mitigate oversmoothing.
H^(l+1) = α * H^(l) + (1 - α) * GCN(H^(l))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import BaseGNN
from src.models.gcn import GCNLayer, gcn_norm


class ResidualGCN(BaseGNN):
    """
    GCN with residual (skip) connections.

    Each layer computes:
        H^(l+1) = α * H^(l) + (1 - α) * σ( Ã_norm H^(l) W^(l) )

    A projection layer is added when input/output dimensions differ.

    Args:
        in_channels:   Input feature size.
        hidden_dim:    Hidden layer size.
        num_classes:   Number of output classes.
        num_layers:    Total GCN layers (≥ 2).
        alpha:         Residual mixing coefficient ∈ [0, 1].
        dropout:       Dropout probability.
    """

    def __init__(
        self,
        in_channels,
        hidden_dim,
        num_classes,
        num_layers=4,
        alpha=0.5,
        dropout=0.5,
    ):
        super().__init__()
        self.alpha = alpha
        self.dropout = dropout
        self.num_layers = num_layers

        if num_layers < 1:
            raise ValueError("ResidualGCN requires at least one layer.")

        dims = [in_channels] + [hidden_dim] * (num_layers - 1) + [num_classes]
        self.layers = nn.ModuleList(
            [GCNLayer(dims[layer_idx], dims[layer_idx + 1]) for layer_idx in range(num_layers)]
        )
        self.projections = nn.ModuleList(
            [
                nn.Identity() if dims[layer_idx] == dims[layer_idx + 1] else nn.Linear(dims[layer_idx], dims[layer_idx + 1])
                for layer_idx in range(num_layers)
            ]
        )
        self.reset_parameters()

    def forward(self, x, edge_index):
        edge_index_norm, norm = gcn_norm(edge_index, num_nodes=x.size(0))

        for layer_idx, layer in enumerate(self.layers):
            residual = self.projections[layer_idx](x)
            out = layer(x, edge_index_norm, norm)

            if layer_idx < self.num_layers - 1:
                out = F.relu(out)
                out = F.dropout(out, p=self.dropout, training=self.training)

            x = self.alpha * residual + (1.0 - self.alpha) * out

        return x

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()
        for projection in self.projections:
            if hasattr(projection, "reset_parameters"):
                projection.reset_parameters()

    def get_embeddings(self, x, edge_index):
        edge_index_norm, norm = gcn_norm(edge_index, num_nodes=x.size(0))
        embeddings = []

        for layer_idx, layer in enumerate(self.layers):
            residual = self.projections[layer_idx](x)
            out = layer(x, edge_index_norm, norm)

            if layer_idx < self.num_layers - 1:
                out = F.relu(out)
                out = F.dropout(out, p=self.dropout, training=self.training)

            x = self.alpha * residual + (1.0 - self.alpha) * out
            embeddings.append(x.detach())

        return embeddings
