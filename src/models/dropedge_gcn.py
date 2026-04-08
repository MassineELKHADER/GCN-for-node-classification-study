"""
DropEdge GCN — randomly drops edges during training to combat oversmoothing.
Reference: Rong et al. (2020) https://arxiv.org/abs/1907.10903
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import BaseGNN
from src.models.gcn import GCNLayer, gcn_norm


def drop_edge(edge_index, drop_rate, training):
    """
    Randomly remove edges during training.

    Args:
        edge_index:  (2, E) edge index.
        drop_rate:   Probability of dropping each edge ∈ [0, 1).
        training:    If False, edges are returned unchanged.
    Returns:
        Filtered (2, E') edge index.
    """
    if not training or drop_rate == 0.0:
        return edge_index

    keep_probability = 1.0 - drop_rate
    mask = torch.rand(edge_index.size(1), device=edge_index.device) < keep_probability

    if int(mask.sum()) == 0:
        random_idx = torch.randint(0, edge_index.size(1), (1,), device=edge_index.device)
        mask[random_idx] = True

    return edge_index[:, mask]


class DropEdgeGCN(BaseGNN):
    """
    Standard GCN + DropEdge regularisation.

    Args:
        in_channels:   Input feature size.
        hidden_dim:    Hidden layer size.
        num_classes:   Number of output classes.
        num_layers:    Total number of GCN layers.
        dropout:       Feature dropout probability.
        drop_rate:     Edge drop probability during training.
    """

    def __init__(
        self,
        in_channels,
        hidden_dim,
        num_classes,
        num_layers=2,
        dropout=0.5,
        drop_rate=0.5,
    ):
        super().__init__()
        self.dropout = dropout
        self.drop_rate = drop_rate
        self.num_layers = num_layers

        if num_layers < 1:
            raise ValueError("DropEdgeGCN requires at least one layer.")

        dims = [in_channels] + [hidden_dim] * (num_layers - 1) + [num_classes]
        self.layers = nn.ModuleList(
            [GCNLayer(dims[layer_idx], dims[layer_idx + 1]) for layer_idx in range(num_layers)]
        )
        self.reset_parameters()

    def forward(self, x, edge_index):
        edge_index = drop_edge(edge_index, self.drop_rate, self.training)
        edge_index_norm, norm = gcn_norm(edge_index, num_nodes=x.size(0))

        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, edge_index_norm, norm)
            if layer_idx < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

    def get_embeddings(self, x, edge_index):
        edge_index_norm, norm = gcn_norm(edge_index, num_nodes=x.size(0))
        embeddings = []

        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, edge_index_norm, norm)
            if layer_idx < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            embeddings.append(x.detach())

        return embeddings
