"""
Shared training loop with WandB integration.

Usage:
    from src.training.trainer import train

    results = train(
        model=my_model,
        data=data,
        config=config,           # dict with lr, weight_decay, epochs
        wandb_group="baselines", # "baselines" | "architectures" | "rewiring"
        run_name="gcn-cora-layers3",
    )
"""
import os

import torch
import torch.nn.functional as F
import wandb
from dotenv import load_dotenv

from src.evaluation.metrics import compute_metrics, compute_oversmoothing_metrics

load_dotenv()


def _init_wandb(config, group, run_name, tags):
    wandb_config = config.get("wandb", {})
    wandb.init(
        project=os.getenv("WANDB_PROJECT", wandb_config.get("project", "gcn-node-classification")),
        entity=os.getenv("WANDB_ENTITY") or wandb_config.get("entity") or None,
        group=group,
        name=run_name,
        tags=tags,
        config=config,
        reinit=True,
    )


def _compute_grad_norm(model):
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        grad_norm = parameter.grad.detach().norm(2).item()
        total += grad_norm * grad_norm
    return total ** 0.5


def _compute_split_loss(logits, labels, mask):
    if mask.dtype != torch.bool:
        mask = mask.bool()
    if int(mask.sum()) == 0:
        return 0.0
    return F.cross_entropy(logits[mask], labels[mask]).item()


def _compute_split_report(logits, labels, mask):
    if mask.dtype != torch.bool:
        mask = mask.bool()

    report = {
        "loss": _compute_split_loss(logits, labels, mask),
    }
    report.update(compute_metrics(logits, labels, mask))
    return report


def _collect_model_info(model):
    return {
        "model/num_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "model/num_trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


def train(
    model,
    data,
    config,
    wandb_group="general",
    run_name=None,
    tags=None,
    device=None,
    use_wandb=True,
    checkpoint_path=None,
    config_file_path=None,
):
    """
    Full training loop with WandB logging.

    Args:
        model:       A torch.nn.Module with forward(x, edge_index) returning logits.
        data:        A PyG Data object (x, edge_index, y, train/val/test masks).
        config:      Dict containing training hyperparameters:
                       lr, weight_decay, epochs
        wandb_group: WandB run group tag — identifies the subcomponent.
        run_name:    Optional descriptive name for this run.
        tags:        Optional list of WandB tags.
        device:      torch.device; auto-detected if None.
        use_wandb:   Set False to skip WandB (useful for quick local tests).

    Returns:
        dict with final test metrics + best_val_accuracy + training history.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training_config = config.get("training", config)
    wandb_config = config.get("wandb", {})
    analysis_config = config.get("analysis", {})

    use_wandb = use_wandb and bool(wandb_config.get("enabled", True))

    model = model.to(device)
    data = data.to(device)

    if use_wandb:
        _init_wandb(config, group=wandb_group, run_name=run_name, tags=tags or [])
        if config_file_path and os.path.exists(config_file_path):
            wandb.save(config_file_path, policy="now")

    optimizer_name = str(training_config.get("optimizer", "adam")).lower()
    optimizer_cls = {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "sgd": torch.optim.SGD,
    }.get(optimizer_name)
    if optimizer_cls is None:
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'.")

    optimizer_kwargs = {
        "lr": training_config.get("lr", 0.01),
        "weight_decay": training_config.get("weight_decay", 5e-4),
    }
    if optimizer_name == "sgd":
        optimizer_kwargs["momentum"] = training_config.get("momentum", 0.9)
    optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)

    epochs = training_config.get("epochs", 200)
    log_every = max(1, int(training_config.get("log_every", 1)))
    early_stopping_metric = str(training_config.get("early_stopping_metric", "accuracy"))
    grad_clip_norm = training_config.get("grad_clip_norm")

    best_val_metric = float("-inf")
    best_epoch = 0
    best_state = None
    best_val_accuracy = float("-inf")
    best_val_f1_macro = float("-inf")
    best_val_loss = float("inf")

    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "train_accuracy": []}

    model_info = _collect_model_info(model)
    system_num_parameters = model_info["model/num_parameters"]
    system_num_trainable_parameters = model_info["model/num_trainable_parameters"]

    if use_wandb:
        wandb.log(model_info)
    for epoch in range(1, epochs + 1):
        # ── Training step ──────────────────────────────────────────────────────
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        grad_norm = _compute_grad_norm(model)
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
        optimizer.step()

        # ── Validation ─────────────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)

        train_report = _compute_split_report(logits, data.y, data.train_mask)
        val_report = _compute_split_report(logits, data.y, data.val_mask)
        val_metric = val_report[early_stopping_metric]
        is_best_epoch = 0

        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_report["loss"])
        history["train_accuracy"].append(train_report["accuracy"])
        history["val_accuracy"].append(val_report["accuracy"])

        if val_metric > best_val_metric:
            best_val_metric = val_metric
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            is_best_epoch = 1

        best_val_accuracy = max(best_val_accuracy, val_report["accuracy"])
        best_val_f1_macro = max(best_val_f1_macro, val_report["f1_macro"])
        best_val_loss = min(best_val_loss, val_report["loss"])

        if use_wandb and epoch % log_every == 0:
            epoch_log = {
                "train/epoch": epoch,
                "train/loss": loss.item(),
                "train/accuracy": train_report["accuracy"],
                "train/f1_macro": train_report["f1_macro"],
                "train/f1_weighted": train_report["f1_weighted"],
                "train/precision_macro": train_report["precision_macro"],
                "train/recall_macro": train_report["recall_macro"],
                "train/lr": optimizer.param_groups[0]["lr"],
                "train/grad_norm": grad_norm,
                "val/loss": val_report["loss"],
                "val/accuracy": val_report["accuracy"],
                "val/f1_macro": val_report["f1_macro"],
                "val/f1_weighted": val_report["f1_weighted"],
                "val/precision_macro": val_report["precision_macro"],
                "val/recall_macro": val_report["recall_macro"],
                "val/best_accuracy": best_val_accuracy,
                "val/best_f1_macro": best_val_f1_macro,
                "val/best_loss": best_val_loss,
                "val/is_best_epoch": is_best_epoch,
            }

            wandb.log(epoch_log)

    # ── Test evaluation with best weights ──────────────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)

    if checkpoint_path and best_state is not None:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "config": config,
                "best_epoch": best_epoch,
                "best_val_metric": best_val_metric,
            },
            checkpoint_path,
        )

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)

    train_report = _compute_split_report(logits, data.y, data.train_mask)
    val_report = _compute_split_report(logits, data.y, data.val_mask)
    test_report = _compute_split_report(logits, data.y, data.test_mask)
    analysis_metrics = {}

    if analysis_config.get("track_embedding_variance", False) and hasattr(model, "get_embeddings"):
        with torch.no_grad():
            embeddings = model.get_embeddings(data.x, data.edge_index)
        max_nodes = int(analysis_config.get("mad_max_nodes", 2000))
        oversmoothing = compute_oversmoothing_metrics(embeddings, data.y, max_nodes=max_nodes)
        analysis_metrics["embedding_variance"] = oversmoothing["embedding_variance_per_layer"]
        analysis_metrics["mad_per_layer"] = oversmoothing["mad_per_layer"]
        analysis_metrics["classwise_variance_per_layer"] = oversmoothing["classwise_variance_per_layer"]

    if use_wandb:
        final_log = {
            "train/loss": train_report["loss"],
            "train/accuracy": train_report["accuracy"],
            "train/f1_macro": train_report["f1_macro"],
            "train/f1_weighted": train_report["f1_weighted"],
            "train/precision_macro": train_report["precision_macro"],
            "train/recall_macro": train_report["recall_macro"],
            "val/loss": val_report["loss"],
            "val/accuracy": val_report["accuracy"],
            "val/f1_macro": val_report["f1_macro"],
            "val/f1_weighted": val_report["f1_weighted"],
            "val/precision_macro": val_report["precision_macro"],
            "val/recall_macro": val_report["recall_macro"],
            "val/best_accuracy": best_val_accuracy,
            "val/best_f1_macro": best_val_f1_macro,
            "val/best_loss": best_val_loss,
            "val/is_best_epoch": 0,
            "best_epoch": best_epoch,
            "model/num_parameters": system_num_parameters,
            "model/num_trainable_parameters": system_num_trainable_parameters,
        }

        final_log.update(
            {
                "test/loss": test_report["loss"],
                "test/accuracy": test_report["accuracy"],
                "test/f1_macro": test_report["f1_macro"],
                "test/f1_weighted": test_report["f1_weighted"],
                "test/precision_macro": test_report["precision_macro"],
                "test/recall_macro": test_report["recall_macro"],
            }
        )

        for layer_idx, variance in enumerate(analysis_metrics.get("embedding_variance", [])):
            final_log[f"val/embedding_variance/layer_{layer_idx}"] = variance
        for layer_idx, mad in enumerate(analysis_metrics.get("mad_per_layer", [])):
            final_log[f"val/mad/layer_{layer_idx}"] = mad
        for layer_idx, cv in enumerate(analysis_metrics.get("classwise_variance_per_layer", [])):
            final_log[f"val/classwise_variance/layer_{layer_idx}"] = cv

        wandb.log(final_log)
        if wandb.run is not None:
            wandb.run.summary["val/best_accuracy"] = best_val_accuracy
            wandb.run.summary["val/best_f1_macro"] = best_val_f1_macro
            wandb.run.summary["val/best_loss"] = best_val_loss
            wandb.run.summary["best_epoch"] = best_epoch
            wandb.run.summary["model/num_parameters"] = system_num_parameters
            wandb.run.summary["model/num_trainable_parameters"] = system_num_trainable_parameters
        wandb.finish()

    return {
        "best_epoch": best_epoch,
        f"best_val_{early_stopping_metric}": best_val_metric,
        "val_best_accuracy": best_val_accuracy,
        "val_best_f1_macro": best_val_f1_macro,
        "val_best_loss": best_val_loss,
        "system_num_parameters": system_num_parameters,
        "system_num_trainable_parameters": system_num_trainable_parameters,
        **{f"train_{k}": v for k, v in train_report.items()},
        **{f"val_{k}": v for k, v in val_report.items()},
        **{f"test_{k}": v for k, v in test_report.items()},
        **analysis_metrics,
        "history": history,
    }
