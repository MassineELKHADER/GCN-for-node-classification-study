"""
Graph Attention Network — implemented from scratch.
Reference: Veličković et al. (2018) https://arxiv.org/abs/1710.10903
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


def _segment_softmax(scores, index, num_nodes):
    """Softmax over edges that share the same destination node."""
    num_heads = scores.size(-1)
    expanded_index = index.unsqueeze(-1).expand(-1, num_heads)

    max_scores = torch.full(
        (num_nodes, num_heads),
        float("-inf"),
        device=scores.device,
        dtype=scores.dtype,
    )
    max_scores.scatter_reduce_(0, expanded_index, scores, reduce="amax", include_self=True)

    stable_scores = scores - max_scores[index]
    exp_scores = stable_scores.exp()

    denom = torch.zeros((num_nodes, num_heads), device=scores.device, dtype=scores.dtype)
    denom.scatter_add_(0, expanded_index, exp_scores)
    return exp_scores / (denom[index] + 1e-16)


class GATLayer(nn.Module):
    """
    Single multi-head GAT layer.

    Attention coefficient: e_ij = LeakyReLU( a^T [Wh_i || Wh_j] )
    α_ij = softmax_j(e_ij)
    h'_i = σ( Σ_j α_ij W h_j )
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        heads=1,
        dropout=0.6,
        concat=True,
    ):
        super().__init__()
        self.heads = heads
        self.out_channels = out_channels
        self.dropout = dropout
        self.concat = concat

        self.W = nn.Parameter(torch.empty(in_channels, heads * out_channels))
        self.a_src = nn.Parameter(torch.empty(heads, out_channels))
        self.a_dst = nn.Parameter(torch.empty(heads, out_channels))
        bias_dim = heads * out_channels if concat else out_channels
        self.bias = nn.Parameter(torch.zeros(bias_dim))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index):
        """
        Args:
            x:           (N, F) input features.
            edge_index:  (2, E) edges (with self-loops).
        Returns:
            (N, heads * out_channels) output features.
        """
        num_nodes = x.size(0)
        edge_index = _add_self_loops(edge_index, num_nodes=num_nodes)
        src, dst = edge_index

        h = x @ self.W
        h = h.view(num_nodes, self.heads, self.out_channels)

        attn_scores = (h[src] * self.a_src).sum(dim=-1) + (h[dst] * self.a_dst).sum(dim=-1)
        attn_scores = self.leaky_relu(attn_scores)
        attn_scores = _segment_softmax(attn_scores, dst, num_nodes=num_nodes)
        attn_scores = F.dropout(attn_scores, p=self.dropout, training=self.training)

        messages = attn_scores.unsqueeze(-1) * h[src]
        out = torch.zeros(
            (num_nodes, self.heads, self.out_channels),
            device=x.device,
            dtype=x.dtype,
        )
        out.index_add_(0, dst, messages)

        if self.concat:
            out = out.reshape(num_nodes, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        return out + self.bias


class GAT(BaseGNN):
    """
    Graph Attention Network with multi-head attention.

    Args:
        in_channels:   Input feature size.
        hidden_dim:    Hidden size per attention head.
        num_classes:   Number of output classes.
        num_layers:    Number of GAT layers (≥ 2).
        heads:         Number of attention heads (concatenated in hidden, averaged in output).
        dropout:       Dropout on attention weights and features.
    """

    def __init__(
        self,
        in_channels,
        hidden_dim,
        num_classes,
        num_layers=2,
        heads=8,
        dropout=0.6,
    ):
        super().__init__()
        self.dropout = dropout
        self.num_layers = num_layers
        self.heads = heads

        if num_layers < 1:
            raise ValueError("GAT requires at least one layer.")

        self.layers = nn.ModuleList()
        if num_layers == 1:
            self.layers.append(
                GATLayer(
                    in_channels=in_channels,
                    out_channels=num_classes,
                    heads=heads,
                    dropout=dropout,
                    concat=False,
                )
            )
        else:
            self.layers.append(
                GATLayer(
                    in_channels=in_channels,
                    out_channels=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                    concat=True,
                )
            )
            for _ in range(num_layers - 2):
                self.layers.append(
                    GATLayer(
                        in_channels=hidden_dim * heads,
                        out_channels=hidden_dim,
                        heads=heads,
                        dropout=dropout,
                        concat=True,
                    )
                )
            self.layers.append(
                GATLayer(
                    in_channels=hidden_dim * heads,
                    out_channels=num_classes,
                    heads=heads,
                    dropout=dropout,
                    concat=False,
                )
            )
        self.reset_parameters()

    def forward(self, x, edge_index):
        for layer_idx, layer in enumerate(self.layers):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = layer(x, edge_index)
            if layer_idx < len(self.layers) - 1:
                x = F.elu(x)
        return x

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()
