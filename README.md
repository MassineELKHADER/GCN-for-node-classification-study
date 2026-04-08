# GCN for Node Classification

Project for the **GRM course (MVA Master)** studying semi-supervised node classification with Graph Convolutional Networks. We investigate whether message passing improves over feature only learning, when depth becomes harmful, and whether architectural or structural modifications can restore deep performance.

**Authors:** Massine El Khader, Ilyas Madah, Elias Al Bouzidi

## Models

| Model | Description |
|---|---|
| MLP | Feature only baseline (no graph structure) |
| GCN | Standard 2 layer Graph Convolutional Network |
| GAT | Graph Attention Network with learned attention weights |
| Residual GCN | GCN with residual shortcuts to reduce smoothing |
| DropEdge GCN | GCN with stochastic edge removal during training |

Rewiring options (applied as graph preprocessing):
- **Curvature rewiring**: removes bottleneck edges and adds bypasses based on Forman curvature
- **K hop augmentation**: inserts shortcut edges between nodes within a bounded hop distance

## Datasets

| Dataset | Nodes | Edges | Classes | Domain |
|---|---|---|---|---|
| Cora | 2,708 | 10,556 | 7 | Citation |
| Citeseer | 3,327 | 9,104 | 6 | Citation |
| PubMed | 19,717 | 88,648 | 3 | Citation |
| Amazon Computers | 13,752 | 491,722 | 10 | Co purchase |
| Coauthor CS | 18,333 | 163,788 | 15 | Co authorship |

Citation datasets use Planetoid public splits (20 labels per class). Amazon Computers and Coauthor CS use custom splits defined in `src/data/datasets.py`.

## Install

```bash
pip install -r requirements.txt
```

## Usage

Prepare datasets:

```bash
python scripts/prepare_datasets.py
```

Run a single experiment:

```bash
python run.py --config config/default/gcn.yaml
```

Preview config without training:

```bash
python run.py --config config/default/gcn.yaml --dry-run
```

Disable WandB:

```bash
python run.py --config config/default/gcn.yaml --no-wandb
```

Submit to Slurm:

```bash
sbatch scripts/submit_train.sh config/default/gcn.yaml
```

Submit all configs in a folder:

```bash
bash scripts/submit_train_all_configs.sh config/config_test
```

## Configs

Each YAML config specifies `name`, `group`, `seed`, `dataset`, `training`, `model`, `rewiring`, `analysis`, `wandb` and `outputs`. Groups organize runs in WandB: `baselines` for MLP, `architectures` for GCN/GAT/Residual/DropEdge, `rewiring` for graph preprocessing experiments.

## Outputs

Results are saved to `results/runs/`. Checkpoints (when enabled) go to `results/checkpoints/`. The resolved config and metrics are also uploaded to WandB.
