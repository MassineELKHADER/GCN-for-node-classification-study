#!/bin/bash

#SBATCH --job-name=mds_project_test
#SBATCH --partition=gpu_prod_long
#SBATCH --constraint=sh
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --output=/usr/users/diffusionts/albouz_eli/GCN-for-node-classification/logs/output_%j.log

set -euo pipefail

PROJECT_ROOT="/usr/users/diffusionts/albouz_eli/GCN-for-node-classification"
DEFAULT_CONFIG="config/default/gcn.yaml"
CONFIG_PATH="${1:-${DEFAULT_CONFIG}}"

cd "${PROJECT_ROOT}"
mkdir -p logs
CONDA_SH="/usr/users/diffusionts/albouz_eli/miniforge3/etc/profile.d/conda.sh"
if [ ! -f "${CONDA_SH}" ]; then
  echo "ERROR: ${CONDA_SH} not found." >&2
  exit 1
fi
source "${CONDA_SH}"

conda activate grm-env

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

echo "Project root: ${PROJECT_ROOT}"
echo "Config: ${CONFIG_PATH}"
echo "Host: $(hostname)"
echo "Python: $(which python)"
echo "Started at: $(date)"

python run.py --config "${CONFIG_PATH}"

echo "Finished at: $(date)"
