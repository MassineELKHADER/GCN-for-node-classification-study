"""Collect all experiment results into a single CSV file."""
import csv
import json
from pathlib import Path

import yaml


def collect_all_results(config_dir="config/config_test", output_csv="results/config_test_results.csv"):
    """Scan all config YAML files, find their result JSONs, and write a combined CSV."""
    config_root = Path(config_dir)
    rows = []

    for config_path in sorted(config_root.rglob("*.yaml")):
        with config_path.open("r") as f:
            config = yaml.safe_load(f) or {}

        config_name = config.get("name", config_path.stem)
        group = config.get("group", "")
        seed = config.get("seed", 42)

        dataset_cfg = config.get("dataset", {})
        dataset_name = dataset_cfg.get("name", "")
        split_cfg = dataset_cfg.get("split", {})

        model_cfg = config.get("model", {})
        model_name = model_cfg.get("name", "")
        num_layers = model_cfg.get("num_layers", "")
        hidden_dim = model_cfg.get("hidden_dim", "")
        heads = model_cfg.get("heads", "")
        alpha = model_cfg.get("alpha", "")
        drop_rate = model_cfg.get("drop_rate", "")

        rewiring_cfg = config.get("rewiring", {})
        training_cfg = config.get("training", {})
        outputs_cfg = config.get("outputs", {})

        # Find result JSON
        result_dir = Path(outputs_cfg.get("dir", "results/runs"))
        run_name = f"{model_name}-{dataset_name}-l{num_layers}-h{hidden_dim}-seed{seed}".replace(" ", "_").lower()
        result_json_path = result_dir / f"{run_name}.json"

        if not result_json_path.exists():
            continue

        with result_json_path.open("r") as f:
            result = json.load(f)

        row = {
            "status": "completed",
            "config_path": str(config_path),
            "config_name": config_name,
            "group": group,
            "dataset": dataset_name,
            "model": model_name,
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "heads": heads,
            "alpha": alpha,
            "drop_rate": drop_rate,
            "rewiring_enabled": rewiring_cfg.get("enabled", False),
            "rewiring_method": rewiring_cfg.get("method", "none"),
            "rewiring_k": rewiring_cfg.get("k", ""),
            "max_added_per_node": rewiring_cfg.get("max_added_per_node", ""),
            "remove_pct": rewiring_cfg.get("remove_pct", ""),
            "add_pct": rewiring_cfg.get("add_pct", ""),
            "split_strategy": split_cfg.get("strategy", "auto"),
            "num_train_per_class": split_cfg.get("num_train_per_class", ""),
            "num_val": split_cfg.get("num_val", ""),
            "seed": seed,
            "epochs": training_cfg.get("epochs", 200),
            "lr": training_cfg.get("lr", ""),
            "weight_decay": training_cfg.get("weight_decay", ""),
            "best_epoch": result.get("best_epoch", ""),
            "val_accuracy": result.get("val_accuracy", result.get("val_best_accuracy", "")),
            "val_f1_macro": result.get("val_f1_macro", result.get("val_best_f1_macro", "")),
            "test_accuracy": result.get("test_accuracy", ""),
            "test_f1_macro": result.get("test_f1_macro", ""),
            "test_f1_weighted": result.get("test_f1_weighted", ""),
            "test_precision_macro": result.get("test_precision_macro", ""),
            "test_recall_macro": result.get("test_recall_macro", ""),
            "test_loss": result.get("test_loss", ""),
            "best_val_f1_macro": result.get("val_best_f1_macro", result.get("best_val_f1_macro", "")),
            "num_nodes": result.get("num_nodes", ""),
            "num_features": result.get("num_features", ""),
            "num_classes": result.get("num_classes", ""),
            "num_edges_before_rewiring": result.get("num_edges_before_rewiring", ""),
            "num_edges_after_rewiring": result.get("num_edges_after_rewiring", ""),
            "checkpoint_exists": (result_dir / "best.pt").exists() or any(result_dir.rglob("best.pt")),
            "result_json_path": str(result_json_path),
        }
        rows.append(row)

    if not rows:
        print("No results found.")
        return

    # Write CSV
    fieldnames = list(rows[0].keys())
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} results to {output_csv}")


if __name__ == "__main__":
    collect_all_results()
