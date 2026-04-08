import argparse
import copy
import inspect
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Run config-driven node-classification experiments.")
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="Path to a YAML config file. Pass multiple times to merge overrides.",
    )
    parser.add_argument("--device", default=None, help="Override device selection: auto, cpu, or cuda.")
    parser.add_argument("--output-dir", default=None, help="Override outputs.dir from config.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable WandB for this invocation.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve config and print planned runs.")
    return parser.parse_args()


def deep_merge(base, override):
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(config_path):
    path = Path(config_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name):
    requested = (device_name or "auto").lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def build_model(model_config, in_channels, num_classes):
    from src.models import MODEL_REGISTRY

    model_name = str(model_config["name"]).lower()
    if model_name not in MODEL_REGISTRY:
        supported = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{model_name}'. Supported models: {supported}")

    model_cls = MODEL_REGISTRY[model_name]
    signature = inspect.signature(model_cls.__init__)
    valid_kwargs = {"in_channels": in_channels, "num_classes": num_classes}

    for key, value in model_config.items():
        if key in {"name"}:
            continue
        if key in signature.parameters:
            valid_kwargs[key] = value

    return model_cls(**valid_kwargs)


def validate_config(config):
    required_top_level = ["dataset", "training", "model"]
    for key in required_top_level:
        if key not in config:
            raise ValueError(f"Missing required top-level config section '{key}'.")

    if "name" not in config:
        raise ValueError("Missing required top-level field 'name'.")

    if "name" not in config["dataset"]:
        raise ValueError("Missing required field 'dataset.name'.")

    if "name" not in config["model"]:
        raise ValueError("Missing required field 'model.name'.")


def apply_rewiring(data, rewiring_config):
    from src.models.rewiring import curvature_rewire, k_hop_augment

    rewired_data = copy.deepcopy(data)
    num_edges_before = int(data.edge_index.size(1))
    metadata = {
        "rewiring_enabled": bool(rewiring_config.get("enabled", False)),
        "rewiring_method": rewiring_config.get("method", "none"),
        "num_edges_before_rewiring": num_edges_before,
    }

    if not rewiring_config.get("enabled", False):
        metadata["num_edges_after_rewiring"] = num_edges_before
        metadata["num_edges_removed"] = 0
        metadata["num_edges_added"] = 0
        return rewired_data, metadata

    original_edge_set = set(map(tuple, data.edge_index.t().tolist()))

    method = str(rewiring_config.get("method", "none")).lower()
    if method == "khop":
        rewired_data.edge_index = k_hop_augment(
            edge_index=rewired_data.edge_index,
            num_nodes=rewired_data.num_nodes,
            k=int(rewiring_config.get("k", 2)),
            max_added_per_node=rewiring_config.get("max_added_per_node"),
        )
    elif method == "curvature":
        rewired_data.edge_index = curvature_rewire(
            edge_index=rewired_data.edge_index,
            num_nodes=rewired_data.num_nodes,
            remove_pct=float(rewiring_config.get("remove_pct", 0.1)),
            add_pct=float(rewiring_config.get("add_pct", 0.1)),
        )
    elif method in {"none", ""}:
        pass
    else:
        raise ValueError(f"Unsupported rewiring method '{method}'.")

    new_edge_set = set(map(tuple, rewired_data.edge_index.t().tolist()))
    num_edges_after = int(rewired_data.edge_index.size(1))
    metadata["num_edges_after_rewiring"] = num_edges_after
    metadata["num_edges_removed"] = len(original_edge_set - new_edge_set)
    metadata["num_edges_added"] = len(new_edge_set - original_edge_set)
    return rewired_data, metadata


def run_name_for(config, dataset_name, seed):
    model_name = config.get("model", {}).get("name", "model")
    num_layers = config.get("model", {}).get("num_layers", "na")
    hidden_dim = config.get("model", {}).get("hidden_dim", "na")
    return f"{model_name}-{dataset_name}-l{num_layers}-h{hidden_dim}-seed{seed}".replace(" ", "_").lower()


def wandb_group_for(config):
    if config.get("wandb", {}).get("group"):
        return config["wandb"]["group"]
    if config.get("group"):
        return config["group"]
    if config.get("rewiring", {}).get("enabled", False):
        return "rewiring"
    if config.get("model", {}).get("name") == "mlp":
        return "baselines"
    return "architectures"


def prepare_output_dirs(config):
    outputs_config = config.get("outputs", {})
    run_dir = Path(outputs_config.get("dir", "results/runs"))
    checkpoint_dir = Path(outputs_config.get("checkpoint_dir", "results/checkpoints"))
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, checkpoint_dir


def save_yaml(path, data):
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def save_json(path, data):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def aggregate_results(results):
    aggregate = {"num_runs": len(results)}
    if not results:
        return aggregate

    numeric_keys = set()
    for result in results:
        for key, value in result.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric_keys.add(key)

    for key in sorted(numeric_keys):
        values = [float(result[key]) for result in results if key in result]
        aggregate[f"{key}_mean"] = float(np.mean(values))
        aggregate[f"{key}_std"] = float(np.std(values))

    return aggregate


def main():
    args = parse_args()

    config = {}
    for config_path in args.config:
        config = deep_merge(config, load_config(config_path))
    validate_config(config)

    if args.device is not None:
        config["device"] = args.device
    if args.output_dir is not None:
        config.setdefault("outputs", {})["dir"] = args.output_dir
    if args.no_wandb:
        config.setdefault("wandb", {})["enabled"] = False

    dataset_names = config.get("datasets") or [config.get("dataset", {}).get("name", "cora")]
    seeds = config.get("seeds") or [config.get("seed", 42)]

    if args.dry_run:
        print(
            json.dumps(
                {
                    "datasets": dataset_names,
                    "seeds": seeds,
                    "device": config.get("device", "auto"),
                    "config": config,
                },
                indent=2,
            )
        )
        return

    device = resolve_device(config.get("device", "auto"))
    run_dir, checkpoint_dir = prepare_output_dirs(config)
    all_results = []

    for dataset_name in dataset_names:
        for seed in seeds:
            from src.data import load_dataset
            from src.training.trainer import train

            resolved_config = copy.deepcopy(config)
            resolved_config["seed"] = seed
            resolved_config.setdefault("dataset", {})["name"] = dataset_name

            set_seed(seed)
            data, num_classes = load_dataset(
                name=dataset_name,
                root=resolved_config.get("dataset", {}).get("root", "data"),
                split_config=resolved_config.get("dataset", {}).get("split", {}),
                seed=seed,
                normalize_features=bool(resolved_config.get("dataset", {}).get("normalize_features", True)),
                make_undirected=bool(resolved_config.get("dataset", {}).get("make_undirected", True)),
            )
            data, rewiring_metadata = apply_rewiring(data, resolved_config.get("rewiring", {}))
            model = build_model(
                model_config=resolved_config["model"],
                in_channels=data.num_features,
                num_classes=num_classes,
            )

            run_name = run_name_for(resolved_config, dataset_name=dataset_name, seed=seed)
            checkpoint_path = None
            if resolved_config.get("outputs", {}).get("save_checkpoint", False):
                checkpoint_config_name = resolved_config.get("name", run_name)
                checkpoint_path = checkpoint_dir / checkpoint_config_name / f"seed{seed}" / "best.pt"

            resolved_config_path = run_dir / f"{run_name}.resolved.yaml"
            if resolved_config.get("outputs", {}).get("save_resolved_config", True) or bool(
                resolved_config.get("wandb", {}).get("enabled", True)
            ):
                save_yaml(resolved_config_path, resolved_config)

            result = train(
                model=model,
                data=data,
                config=resolved_config,
                wandb_group=wandb_group_for(resolved_config),
                run_name=run_name,
                tags=resolved_config.get("wandb", {}).get("tags"),
                device=device,
                use_wandb=bool(resolved_config.get("wandb", {}).get("enabled", True)),
                checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
                config_file_path=str(resolved_config_path),
            )

            result.update(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "model": resolved_config["model"]["name"],
                    "device": str(device),
                    "num_nodes": int(data.num_nodes),
                    "num_features": int(data.num_features),
                    "num_classes": int(num_classes),
                    **rewiring_metadata,
                }
            )
            all_results.append(result)

            if resolved_config.get("outputs", {}).get("save_run_results", True):
                save_json(run_dir / f"{run_name}.json", result)
            print(
                f"[{dataset_name} seed={seed}] "
                f"val={result.get('val_accuracy', 0.0):.4f} "
                f"test={result.get('test_accuracy', 0.0):.4f}"
            )

    summary = aggregate_results(all_results)
    summary["generated_at"] = datetime.utcnow().isoformat() + "Z"
    summary["results"] = all_results

    if config.get("outputs", {}).get("save_summary", True):
        summary_name = config.get("name", "experiment_summary")
        save_json(run_dir / f"{summary_name}_summary.json", summary)

    print(json.dumps(aggregate_results(all_results), indent=2))


if __name__ == "__main__":
    main()
