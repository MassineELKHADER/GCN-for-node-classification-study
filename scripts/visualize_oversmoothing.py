"""
t-SNE visualization of per-layer GCN embeddings.

Loads a trained GCN checkpoint, extracts intermediate-layer embeddings via
model.get_embeddings(), and produces one t-SNE scatter plot per layer.
Plots are saved to results/figures/<run_name>/.

Usage:
    python scripts/visualize_oversmoothing.py \
        --config config/default/gcn.yaml \
        --config config/config_test/gcn/cora/depth_8.yaml \
        --checkpoint results/checkpoints/config_test/gcn/cora/depth_8/seed42/best.pt \
        [--output-dir results/figures] \
        [--max-nodes 2000]

If --checkpoint is omitted the model weights are random (useful for
comparing the initialisation baseline against trained embeddings).
"""
import argparse
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# Make repo root importable when called as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── helpers ────────────────────────────────────────────────────────────────

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def deep_merge(base, override):
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def compute_mad(embeddings):
    norms = embeddings.norm(dim=1, keepdim=True).clamp(min=1e-8)
    normalized = embeddings / norms
    sim = normalized @ normalized.t()
    mask = ~torch.eye(sim.size(0), dtype=torch.bool)
    return (1.0 - sim[mask].mean()).item()


def compute_classwise_variance(embeddings, labels):
    variances = []
    for c in labels.unique():
        e = embeddings[labels == c]
        if e.size(0) > 1:
            variances.append(e.var(dim=0).mean().item())
    return float(sum(variances) / len(variances)) if variances else 0.0


# ── main ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", action="append", required=True,
                   help="YAML config file(s). Pass multiple times to merge.")
    p.add_argument("--checkpoint", default=None,
                   help="Path to a .pt checkpoint produced by trainer.py.")
    p.add_argument("--output-dir", default="results/figures",
                   help="Directory to write the PNG plots.")
    p.add_argument("--max-nodes", type=int, default=2000,
                   help="Subsample this many nodes for t-SNE (speed vs. quality).")
    p.add_argument("--tsne-perplexity", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    # ── imports ──────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TABLEAU_COLORS
    from sklearn.manifold import TSNE

    # ── config ───────────────────────────────────────────────────────────
    config = {}
    for path in args.config:
        config = deep_merge(config, load_config(path))

    dataset_name = config.get("dataset", {}).get("name", "unknown")
    model_name   = config.get("model", {}).get("name", "gcn")
    num_layers   = config.get("model", {}).get("num_layers", 2)
    run_name     = config.get("name", f"{model_name}_{dataset_name}_l{num_layers}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ── dataset ──────────────────────────────────────────────────────────
    from src.data import load_dataset
    data, num_classes = load_dataset(
        name=dataset_name,
        root=config.get("dataset", {}).get("root", "data"),
        split_config=config.get("dataset", {}).get("split", {}),
        seed=config.get("seed", 42),
        normalize_features=bool(config.get("dataset", {}).get("normalize_features", True)),
        make_undirected=bool(config.get("dataset", {}).get("make_undirected", True)),
    )

    # ── rewiring (if any) ─────────────────────────────────────────────────
    from run import apply_rewiring
    data, _ = apply_rewiring(data, config.get("rewiring", {}))

    # ── model ────────────────────────────────────────────────────────────
    import inspect
    from src.models import MODEL_REGISTRY

    model_cfg = config.get("model", {})
    model_cls = MODEL_REGISTRY[model_name]
    sig = inspect.signature(model_cls.__init__)
    kwargs = {"in_channels": data.num_features, "num_classes": num_classes}
    for k, v in model_cfg.items():
        if k != "name" and k in sig.parameters:
            kwargs[k] = v
    model = model_cls(**kwargs)
    model.eval()

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint given — using random weights.")

    if not hasattr(model, "get_embeddings"):
        print(f"Model '{model_name}' does not implement get_embeddings(). Exiting.")
        sys.exit(1)

    # ── extract embeddings ────────────────────────────────────────────────
    with torch.no_grad():
        embeddings_list = model.get_embeddings(data.x, data.edge_index)

    labels = data.y.cpu()

    # ── subsample for speed ───────────────────────────────────────────────
    n = data.num_nodes
    if n > args.max_nodes:
        idx = torch.randperm(n)[:args.max_nodes]
    else:
        idx = torch.arange(n)
    labels_sub = labels[idx]

    # ── output dir ────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── colour palette ────────────────────────────────────────────────────
    palette = list(TABLEAU_COLORS.values())
    while len(palette) < num_classes:
        palette += palette
    colors = [palette[c] for c in labels_sub.tolist()]

    # ── compute metrics table ─────────────────────────────────────────────
    print(f"\n{'Layer':>6}  {'MAD':>8}  {'ClassVar':>10}  {'RawVar':>10}")
    print("-" * 42)

    for layer_idx, emb in enumerate(embeddings_list):
        emb_sub = emb[idx].cpu()
        mad = compute_mad(emb_sub)
        cv  = compute_classwise_variance(emb_sub, labels_sub)
        rv  = emb_sub.var(dim=0).mean().item()
        print(f"{layer_idx:>6}  {mad:>8.4f}  {cv:>10.4f}  {rv:>10.4f}")

        # t-SNE
        emb_np = emb_sub.float().numpy()
        perp = min(args.tsne_perplexity, emb_np.shape[0] - 1)
        tsne_coords = TSNE(
            n_components=2,
            perplexity=perp,
            random_state=args.seed,
            n_jobs=-1,
        ).fit_transform(emb_np)

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(tsne_coords[:, 0], tsne_coords[:, 1],
                   c=colors, s=6, alpha=0.7, linewidths=0)
        ax.set_title(
            f"{run_name} — layer {layer_idx + 1}/{len(embeddings_list)}\n"
            f"MAD={mad:.3f}  ClassVar={cv:.4f}  RawVar={rv:.4f}",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])

        # Legend patches
        import matplotlib.patches as mpatches
        handles = [
            mpatches.Patch(color=palette[c], label=f"class {c}")
            for c in range(num_classes)
        ]
        ax.legend(handles=handles, fontsize=7, markerscale=1.5,
                  loc="upper right", framealpha=0.7)

        plot_path = out_dir / f"tsne_layer{layer_idx + 1:02d}.png"
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"  saved {plot_path}")

    print(f"\nAll plots written to {out_dir}/")


if __name__ == "__main__":
    main()
