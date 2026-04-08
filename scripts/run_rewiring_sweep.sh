#!/usr/bin/env bash
# Run the full curvature and k-hop parameter sweep.
# Usage: bash scripts/run_rewiring_sweep.sh [--no-wandb]
#
# Runs all 9 curvature configs + 3 k-hop configs per dataset.
# Results are saved under results/config_test/gcn/<dataset>/curvature_sweep/
# and results/config_test/gcn/<dataset>/khop_sweep/

set -e
EXTRA_ARGS="${@}"
PYTHON="/tmp/ilyas/venv/bin/python"
BASE="config/config_test/gcn"
DEFAULT_CFG="config/default/gcn.yaml"

DATASETS=(cora amazon-computers coauthor-cs)

echo "=== Curvature sweep ==="
for ds in "${DATASETS[@]}"; do
  echo "--- $ds ---"
  for cfg in "${BASE}/${ds}"/curvature_rm*.yaml; do
    echo "  $cfg"
    $PYTHON run.py --config "$DEFAULT_CFG" --config "$cfg" --no-wandb $EXTRA_ARGS
  done
done

echo ""
echo "=== k-hop sweep ==="
for ds in "${DATASETS[@]}"; do
  echo "--- $ds ---"
  for cfg in "${BASE}/${ds}"/khop_max*.yaml; do
    echo "  $cfg"
    $PYTHON run.py --config "$DEFAULT_CFG" --config "$cfg" --no-wandb $EXTRA_ARGS
  done
done

echo ""
echo "Sweep complete."
