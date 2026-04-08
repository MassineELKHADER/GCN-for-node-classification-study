"""
Dataset loading and splitting utilities.

Usage:
    from src.data import load_dataset
    data, num_classes = load_dataset(
        name="cora",
        root="data",
        split_config={"strategy": "auto", "num_train_per_class": 20, "num_val": 500},
        seed=42,
        normalize_features=True,
        make_undirected=True,
    )
"""
import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import Amazon, Coauthor, Planetoid

# ── dataset registry ───────────────────────────────────────────────────────

_PLANETOID = {"cora", "citeseer", "pubmed"}

_AMAZON = {
    "amazon-computers": "Computers",
    "amazon-photo": "Photo",
}

_COAUTHOR = {
    "coauthor-cs": "CS",
    "coauthor-physics": "Physics",
}


# ── public API ─────────────────────────────────────────────────────────────

def load_dataset(
    name,
    root="data",
    split_config=None,
    seed=42,
    normalize_features=True,
    make_undirected=True,
):
    """
    Load a dataset and return (data, num_classes).

    Supports: cora, citeseer, pubmed, amazon-computers, amazon-photo,
              coauthor-cs, coauthor-physics.

    Args:
        name:               Dataset name (case-insensitive).
        root:               Directory for cached raw/processed files.
        split_config:       Dict controlling the train/val/test split.
          strategy:         "auto"  — use the dataset's built-in split (Planetoid)
                                      or fall back to per_class for others.
                            "per_class" — sample num_train_per_class per class,
                                         then num_val validation nodes.
          num_train_per_class: Labels per class for training.
          num_val:          Number of validation nodes.
          num_test:         Number of test nodes (None → all remaining).
          label_budget:     Hard cap on total training nodes (applied after
                            per-class selection; trims uniformly across classes).
        seed:               Random seed for reproducible splits.
        normalize_features: Apply row-wise L1 normalisation to node features.
        make_undirected:    Symmetrise the edge index.

    Returns:
        (data, num_classes) where data is a PyG Data object with
        .x, .edge_index, .y, .train_mask, .val_mask, .test_mask.
    """
    split_config = split_config or {}
    name_lower = name.lower()

    transforms = _build_transforms(normalize_features, make_undirected)
    dataset = _load_raw(name_lower, root, transforms)
    data = dataset[0]
    num_classes = dataset.num_classes

    strategy = str(split_config.get("strategy", "auto")).lower()
    is_planetoid = name_lower in _PLANETOID

    if strategy == "auto" and is_planetoid:
        # Use the standard Planetoid public split (already in data.train_mask etc.)
        pass
    else:
        # Build a fresh per-class split (covers "per_class" + non-Planetoid "auto")
        data = _apply_per_class_split(
            data=data,
            num_classes=num_classes,
            num_train_per_class=int(split_config.get("num_train_per_class", 20)),
            num_val=int(split_config.get("num_val", 500)),
            num_test=split_config.get("num_test"),
            label_budget=split_config.get("label_budget"),
            seed=seed,
        )

    return data, num_classes


# ── internals ──────────────────────────────────────────────────────────────

def _build_transforms(normalize_features, make_undirected):
    transform_list = []
    if make_undirected:
        transform_list.append(T.ToUndirected())
    if normalize_features:
        transform_list.append(T.NormalizeFeatures())
    return T.Compose(transform_list) if transform_list else None


def _load_raw(name, root, transform):
    kwargs = {"root": root, "transform": transform}

    if name in _PLANETOID:
        return Planetoid(name=name.capitalize(), **kwargs)

    if name in _AMAZON:
        return Amazon(name=_AMAZON[name], **kwargs)

    if name in _COAUTHOR:
        return Coauthor(name=_COAUTHOR[name], **kwargs)

    raise ValueError(
        f"Unknown dataset '{name}'. Supported: "
        + ", ".join(sorted(_PLANETOID | set(_AMAZON) | set(_COAUTHOR)))
    )


def _apply_per_class_split(
    data,
    num_classes,
    num_train_per_class,
    num_val,
    num_test=None,
    label_budget=None,
    seed=42,
):
    """Create deterministic train/val/test masks from scratch."""
    rng = torch.Generator()
    rng.manual_seed(seed)

    n = data.num_nodes
    y = data.y

    train_indices = []
    for c in range(num_classes):
        class_nodes = (y == c).nonzero(as_tuple=False).view(-1)
        perm = torch.randperm(class_nodes.size(0), generator=rng)
        chosen = class_nodes[perm[:num_train_per_class]]
        train_indices.append(chosen)
    train_indices = torch.cat(train_indices)

    # Apply label budget (uniform trim if over budget)
    if label_budget is not None and len(train_indices) > label_budget:
        perm = torch.randperm(len(train_indices), generator=rng)
        train_indices = train_indices[perm[:label_budget]]

    # Remaining nodes → pool for val / test
    train_set = set(train_indices.tolist())
    remaining = torch.tensor([i for i in range(n) if i not in train_set])
    perm = torch.randperm(remaining.size(0), generator=rng)
    remaining = remaining[perm]

    val_indices  = remaining[:num_val]
    if num_test is None:
        test_indices = remaining[num_val:]
    else:
        test_indices = remaining[num_val: num_val + int(num_test)]

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[train_indices] = True
    val_mask[val_indices]     = True
    test_mask[test_indices]   = True

    data.train_mask = train_mask
    data.val_mask   = val_mask
    data.test_mask  = test_mask
    return data
