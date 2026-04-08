from src.models.dropedge_gcn import DropEdgeGCN
from src.models.gat import GAT
from src.models.gcn import GCN
from src.models.mlp import MLP
from src.models.residual_gcn import ResidualGCN

MODEL_REGISTRY = {
    "mlp": MLP,
    "gcn": GCN,
    "gat": GAT,
    "residual_gcn": ResidualGCN,
    "dropedge_gcn": DropEdgeGCN,
}

__all__ = [
    "MODEL_REGISTRY",
    "DropEdgeGCN",
    "GAT",
    "GCN",
    "MLP",
    "ResidualGCN",
]
