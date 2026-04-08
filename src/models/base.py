"""
Abstract base class that all GNN models must inherit from.
Enforces a consistent interface for the shared trainer.
"""
from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseGNN(ABC, nn.Module):
    """
    Base interface for all models in this project.

    Subclasses must implement:
        forward(x, edge_index) returns (N, num_classes) logits
        reset_parameters()
    """

    @abstractmethod
    def forward(self, x, edge_index):
        """
        Args:
            x:           (N, F) node feature matrix.
            edge_index:  (2, E) edge index in COO format.
        Returns:
            (N, C) logits — NOT softmax/log-softmax.
        """
        ...

    @abstractmethod
    def reset_parameters(self):
        """Re-initialise all learnable parameters (for clean experiment reruns)."""
        ...

    def __repr__(self):
        param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"{self.__class__.__name__}(params={param_count:,})"
