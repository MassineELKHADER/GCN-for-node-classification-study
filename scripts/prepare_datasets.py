import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SUPPORTED_DATASET_NAMES = [
    "amazon-computers",
    "amazon-photo",
    "citeseer",
    "coauthor-cs",
    "coauthor-physics",
    "cora",
    "pubmed",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Download and process supported datasets.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=SUPPORTED_DATASET_NAMES,
        help="Dataset names to prepare. Defaults to all supported datasets.",
    )
    parser.add_argument("--root", default="data", help="Dataset root directory.")
    parser.add_argument("--seed", type=int, default=42, help="Seed used for generated splits.")
    return parser.parse_args()


def main():
    args = parse_args()
    from src.data import load_dataset

    for dataset_name in args.datasets:
        print(f"Preparing {dataset_name}...")
        data, num_classes = load_dataset(
            name=dataset_name,
            root=args.root,
            seed=args.seed,
        )
        print(
            f"  done: nodes={data.num_nodes}, edges={data.edge_index.size(1)}, "
            f"features={data.num_features}, classes={num_classes}, "
            f"train={int(data.train_mask.sum())}, "
            f"val={int(data.val_mask.sum())}, "
            f"test={int(data.test_mask.sum())}"
        )


if __name__ == "__main__":
    main()
