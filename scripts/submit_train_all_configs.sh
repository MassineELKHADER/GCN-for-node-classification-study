#!/bin/bash

set -euo pipefail

PROJECT_ROOT="/usr/users/diffusionts/albouz_eli/GCN-for-node-classification"
DEFAULT_CONFIG_DIR="config/config_test"
CONFIG_DIR="${1:-${DEFAULT_CONFIG_DIR}}"
ALLOWED_NODES=(sh02 sh03 sh17)

cd "${PROJECT_ROOT}"

if [ ! -d "${CONFIG_DIR}" ]; then
  echo "ERROR: config directory '${CONFIG_DIR}' does not exist." >&2
  exit 1
fi

mapfile -t CONFIG_PATHS < <(find "${CONFIG_DIR}" -type f \( -name "*.yaml" -o -name "*.yml" \) | sort)

if [ "${#CONFIG_PATHS[@]}" -eq 0 ]; then
  echo "ERROR: no YAML configs found under '${CONFIG_DIR}'." >&2
  exit 1
fi

echo "Submitting ${#CONFIG_PATHS[@]} config(s) from ${CONFIG_DIR}"
echo "Allowed nodes: ${ALLOWED_NODES[*]}"

for idx in "${!CONFIG_PATHS[@]}"; do
  config_path="${CONFIG_PATHS[$idx]}"
  node="${ALLOWED_NODES[$(( idx % ${#ALLOWED_NODES[@]} ))]}"
  echo "Submitting: ${config_path} on ${node}"
  sbatch --nodelist="${node}" scripts/submit_train.sh "${config_path}"

  if [ "$idx" -lt "$(( ${#CONFIG_PATHS[@]} - 1 ))" ]; then
    if [ "$idx" -lt 3 ]; then
      total_delay="$(awk -v r="$RANDOM" 'BEGIN { printf "%.3f", 1.0 + (r / 32767.0) * 0.5 }')"
    else
      random_delay=$(( RANDOM % 3 + 1 ))
      total_delay=$(( 3 + random_delay ))
    fi
    echo "Sleeping ${total_delay}s before next submission"
    sleep "${total_delay}"
  fi
done
