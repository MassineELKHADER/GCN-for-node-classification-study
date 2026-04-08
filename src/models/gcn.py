"""
Graph Convolutional Network — implemented from scratch.
Reference: Kipf & Welling (2017) https://arxiv.org/abs/1609.02907

H^(l+1) = σ( D̃^(-1/2) Ã D̃^(-1/2) H^(l) W^(l) )
  where Ã = A + I,  D̃_ii = Σ_j Ã_ij

Subcomponent 1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import BaseGNN


def _remove_self_loops(edge_index):
    mask = edge_index[0] != edge_index[1]
    return edge_index[:, mask]


def _add_self_loops(edge_index, num_nodes):
    edge_index = _remove_self_loops(edge_index)
    loops = torch.arange(num_nodes, device=edge_index.device, dtype=edge_index.dtype)
    loop_index = torch.stack([loops, loops], dim=0)
    return torch.cat([edge_index, loop_index], dim=1)


def _degree(index, num_nodes, dtype):
    deg = torch.zeros(num_nodes, dtype=dtype, device=index.device)
    deg.scatter_add_(0, index, torch.ones_like(index, dtype=dtype))
    return deg


def gcn_norm(edge_index, num_nodes):
    """
    Compute symmetric normalisation coefficients D̃^(-1/2) Ã D̃^(-1/2).

    Returns:
        (edge_index_with_loops, norm)  — norm[e] is the weight for edge e.
    """
    edge_index = _add_self_loops(edge_index, num_nodes=num_nodes)
    row, col = edge_index
    deg = _degree(col, num_nodes=num_nodes, dtype=torch.float)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return edge_index, norm


class GCNLayer(nn.Module):
    """Single GCN layer: normalised adjacency + linear transform."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, norm):
        # Linear transform
        x = x @ self.weight

        # Sparse message passing: Ã_norm x
        row, col = edge_index
        agg = torch.zeros_like(x)
        agg.scatter_add_(0, col.unsqueeze(-1).expand_as(x[row]), norm.unsqueeze(-1) * x[row])

        return agg + self.bias


class GCN(BaseGNN):
    """
    Stacked GCN with configurable depth.

    Args:
        in_channels:   Input feature size.
        hidden_dim:    Hidden layer size.
        num_classes:   Number of output classes.
        num_layers:    Total number of GCN layers (≥ 2).
        dropout:       Dropout probability applied between layers.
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
        self.num_layers = num_layers

        dims = [in_channels] + [hidden_dim] * (num_layers - 1) + [num_classes]
        self.layers = nn.ModuleList(
            [GCNLayer(dims[i], dims[i + 1]) for i in range(num_layers)]
        )
        self.reset_parameters()

    def forward(self, x, edge_index):
        edge_index_norm, norm = gcn_norm(edge_index, num_nodes=x.size(0))

        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index_norm, norm)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def get_embeddings(self, x, edge_index):
        """Return intermediate layer embeddings (useful for oversmoothing analysis)."""
        edge_index_norm, norm = gcn_norm(edge_index, num_nodes=x.size(0))
        embeddings = []
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index_norm, norm)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            embeddings.append(x.detach())
        return embeddings

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()
