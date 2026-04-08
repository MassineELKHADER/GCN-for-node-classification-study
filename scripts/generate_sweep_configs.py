"""
Generate curvature and k-hop sweep config files.

Usage:
    python scripts/generate_sweep_configs.py
"""
import os
import yaml

REMOVE_PCTS = [0.05, 0.1, 0.2]
ADD_PCTS = [0.05, 0.1, 0.2]
KHOP_MAX_PER_NODE = [1, 2, 3]

DATASETS = {
    "cora": {
        "split": {
            "strategy": "auto",
            "num_train_per_class": 20,
            "num_val": 500,
        },
        "wandb_enabled": False,
        "tags_extra": ["cora"],
    },
    "amazon-computers": {
        "split": {
            "strategy": "per_class",
            "num_train_per_class": 20,
            "num_val": 1000,
        },
        "wandb_enabled": True,
        "tags_extra": ["amazon-computers"],
    },
    "coauthor-cs": {
        "split": {
            "strategy": "per_class",
            "num_train_per_class": 20,
            "num_val": 1000,
        },
        "wandb_enabled": True,
        "tags_extra": ["coauthor-cs"],
    },
}


def make_base(dataset_name, dataset_info):
    split = {
        "strategy": dataset_info["split"]["strategy"],
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "test_ratio": 0.2,
        "train_examples": None,
        "val_examples": None,
        "test_examples": None,
        "num_train_per_class": dataset_info["split"]["num_train_per_class"],
        "num_val": dataset_info["split"]["num_val"],
        "num_test": None,
        "label_budget": None,
    }
    return {
        "seed": 42,
        "dataset": {
            "name": dataset_name,
            "root": "data",
            "normalize_features": True,
            "make_undirected": True,
            "split": split,
        },
        "training": {
            "optimizer": "adam",
            "epochs": 200,
            "lr": 0.01,
            "weight_decay": 5e-4,
            "momentum": 0.9,
            "grad_clip_norm": None,
            "early_stopping_metric": "f1_macro",
            "log_every": 1,
        },
        "model": {
            "name": "gcn",
            "hidden_dim": 64,
            "num_layers": 4,
            "dropout": 0.5,
        },
        "analysis": {
            "track_embedding_variance": True,
        },
    }


def write_config(path, cfg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"  wrote {path}")


def generate_curvature_sweep():
    for dataset_name, dataset_info in DATASETS.items():
        ds_slug = dataset_name.replace("-", "_")
        config_dir = f"config/config_test/gcn/{dataset_name}"

        for remove_pct in REMOVE_PCTS:
            for add_pct in ADD_PCTS:
                r_str = str(remove_pct).replace(".", "")
                a_str = str(add_pct).replace(".", "")
                exp_name = f"gcn_{ds_slug}_curvature_rm{r_str}_add{a_str}"
                filename = f"curvature_rm{r_str}_add{a_str}.yaml"
                path = os.path.join(config_dir, filename)

                cfg = make_base(dataset_name, dataset_info)
                cfg["name"] = exp_name
                cfg["group"] = "rewiring"
                cfg["rewiring"] = {
                    "enabled": True,
                    "method": "curvature",
                    "k": 2,
                    "max_added_per_node": None,
                    "remove_pct": remove_pct,
                    "add_pct": add_pct,
                }
                cfg["wandb"] = {
                    "enabled": dataset_info["wandb_enabled"],
                    "project": "gcn-node-classification",
                    "entity": None,
                    "group": "rewiring",
                    "tags": ["gcn", "rewiring", "curvature"] + dataset_info["tags_extra"],
                }
                cfg["outputs"] = {
                    "dir": f"results/config_test/gcn/{dataset_name}/curvature_sweep",
                    "save_run_results": True,
                    "save_resolved_config": True,
                    "save_summary": True,
                    "save_checkpoint": False,
                    "checkpoint_dir": f"results/checkpoints/config_test/gcn/{dataset_name}",
                }
                write_config(path, cfg)


def generate_khop_sweep():
    for dataset_name, dataset_info in DATASETS.items():
        ds_slug = dataset_name.replace("-", "_")
        config_dir = f"config/config_test/gcn/{dataset_name}"

        for max_per_node in KHOP_MAX_PER_NODE:
            exp_name = f"gcn_{ds_slug}_khop_max{max_per_node}"
            filename = f"khop_max{max_per_node}.yaml"
            path = os.path.join(config_dir, filename)

            cfg = make_base(dataset_name, dataset_info)
            cfg["name"] = exp_name
            cfg["group"] = "rewiring"
            cfg["rewiring"] = {
                "enabled": True,
                "method": "khop",
                "k": 2,
                "max_added_per_node": max_per_node,
                "remove_pct": 0.1,
                "add_pct": 0.1,
            }
            cfg["wandb"] = {
                "enabled": dataset_info["wandb_enabled"],
                "project": "gcn-node-classification",
                "entity": None,
                "group": "rewiring",
                "tags": ["gcn", "rewiring", "khop"] + dataset_info["tags_extra"],
            }
            cfg["outputs"] = {
                "dir": f"results/config_test/gcn/{dataset_name}/khop_sweep",
                "save_run_results": True,
                "save_resolved_config": True,
                "save_summary": True,
                "save_checkpoint": False,
                "checkpoint_dir": f"results/checkpoints/config_test/gcn/{dataset_name}",
            }
            write_config(path, cfg)


if __name__ == "__main__":
    print("Generating curvature sweep configs...")
    generate_curvature_sweep()
    print("\nGenerating k-hop sweep configs...")
    generate_khop_sweep()
    print("\nDone.")
