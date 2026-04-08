"""
Shared evaluation metrics — used by all subcomponents.

Usage:
    from src.evaluation.metrics import compute_metrics
    metrics = compute_metrics(logits, data.y, data.test_mask)
"""
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_metrics(logits, labels, mask):
    """
    Compute classification metrics on the masked subset of nodes.

    Args:
        logits:  (N, C) tensor of raw model outputs.
        labels:  (N,)   tensor of ground-truth class indices.
        mask:    (N,)   boolean mask selecting the evaluation nodes.

    Returns:
        dict with keys: accuracy, f1_macro, f1_weighted, precision_macro, recall_macro
    """
    if mask.dtype != torch.bool:
        mask = mask.bool()

    if int(mask.sum()) == 0:
        return {
            "accuracy": 0.0,
            "f1_macro": 0.0,
            "f1_weighted": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
        }

    preds = logits[mask].argmax(dim=-1).cpu()
    true = labels[mask].cpu()

    accuracy = (preds == true).float().mean().item()

    preds_np = preds.numpy()
    true_np = true.numpy()
    f1_macro = f1_score(true_np, preds_np, average="macro", zero_division=0)
    f1_weighted = f1_score(true_np, preds_np, average="weighted", zero_division=0)
    precision = precision_score(true_np, preds_np, average="macro", zero_division=0)
    recall = recall_score(true_np, preds_np, average="macro", zero_division=0)

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "precision_macro": precision,
        "recall_macro": recall,
    }


def _compute_classification_metrics(labels, preds):
    num_classes = int(torch.stack([labels.max(), preds.max()]).max().item()) + 1
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.float64)

    for true_label, pred_label in zip(labels, preds):
        confusion[int(true_label), int(pred_label)] += 1.0

    true_positives = confusion.diag()
    predicted = confusion.sum(dim=0)
    support = confusion.sum(dim=1)

    precision_per_class = true_positives / predicted.clamp(min=1.0)
    recall_per_class = true_positives / support.clamp(min=1.0)
    f1_per_class = 2.0 * precision_per_class * recall_per_class / (
        precision_per_class + recall_per_class
    ).clamp(min=1e-12)

    macro_precision = precision_per_class.mean().item()
    macro_recall = recall_per_class.mean().item()
    macro_f1 = f1_per_class.mean().item()
    weighted_f1 = (f1_per_class * support / support.sum().clamp(min=1.0)).sum().item()

    return macro_precision, macro_recall, macro_f1, weighted_f1


def compute_mad(embeddings, max_nodes=2000):
    """
    Mean Average Distance: 1 - mean pairwise cosine similarity.
    Lower MAD => embeddings are more similar => more oversmoothed.

    Args:
        embeddings: (N, D) node embedding matrix.
        max_nodes:  Subsample to this many nodes for large graphs.

    Returns:
        Scalar MAD value in [0, 2].
    """
    n = embeddings.size(0)
    if n > max_nodes:
        idx = torch.randperm(n, device=embeddings.device)[:max_nodes]
        embeddings = embeddings[idx]

    norms = embeddings.norm(dim=1, keepdim=True).clamp(min=1e-8)
    normalized = embeddings / norms
    sim_matrix = normalized @ normalized.t()
    # Exclude diagonal (self-similarity = 1)
    mask = ~torch.eye(sim_matrix.size(0), dtype=torch.bool, device=sim_matrix.device)
    mean_cos_sim = sim_matrix[mask].mean().item()
    return 1.0 - mean_cos_sim


def compute_classwise_variance(embeddings, labels):
    """
    Mean per-class embedding variance (averaged over feature dims and classes).
    Lower => embeddings within each class have collapsed => more oversmoothed.

    Args:
        embeddings: (N, D) node embedding matrix.
        labels:     (N,)  ground-truth class indices.

    Returns:
        Scalar mean class-wise variance.
    """
    variances = []
    for c in labels.unique():
        class_embs = embeddings[labels == c]
        if class_embs.size(0) > 1:
            variances.append(class_embs.var(dim=0).mean().item())
    if not variances:
        return 0.0
    return float(sum(variances) / len(variances))


def compute_oversmoothing_metrics(
    embeddings_list,
    labels,
    max_nodes=2000,
):
    """
    Compute oversmoothing metrics across all layers.

    Args:
        embeddings_list: List of (N, D) tensors, one per layer.
        labels:          (N,) ground-truth class indices.
        max_nodes:       Subsample limit for MAD computation.

    Returns:
        dict with keys:
          mad_per_layer:              list of MAD values per layer
          classwise_variance_per_layer: list of class-wise variance per layer
          embedding_variance_per_layer: list of raw mean variance per layer
    """
    mad_per_layer = []
    classwise_var_per_layer = []
    raw_var_per_layer = []

    for emb in embeddings_list:
        emb_cpu = emb.detach().cpu()
        labels_cpu = labels.cpu()
        mad_per_layer.append(compute_mad(emb_cpu, max_nodes=max_nodes))
        classwise_var_per_layer.append(compute_classwise_variance(emb_cpu, labels_cpu))
        raw_var_per_layer.append(emb_cpu.var(dim=0).mean().item())

    return {
        "mad_per_layer": mad_per_layer,
        "classwise_variance_per_layer": classwise_var_per_layer,
        "embedding_variance_per_layer": raw_var_per_layer,
    }
