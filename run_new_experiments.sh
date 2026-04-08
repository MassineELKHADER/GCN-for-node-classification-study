#!/bin/bash
# Run all new experiments sequentially on local GPU
# Order: fast citation graphs first, then larger graphs

set -e

CONDA_ENV="grm-env"
RUN_CMD="conda run -n $CONDA_ENV python run.py --no-wandb --config"

echo "============================================"
echo "Running new experiments (18 configs)"
echo "============================================"

# Group 1: Depth study completion (Citeseer)
echo "[1/18] GCN Citeseer depth 4..."
$RUN_CMD config/config_test/gcn/citeseer/depth_4.yaml

echo "[2/18] GCN Citeseer depth 8..."
$RUN_CMD config/config_test/gcn/citeseer/depth_8.yaml

# Group 2: 8-layer mitigation (Cora)
echo "[3/18] Residual GCN Cora depth 8..."
$RUN_CMD config/config_test/residual_gcn/cora/depth_8.yaml

echo "[4/18] DropEdge GCN Cora depth 8..."
$RUN_CMD config/config_test/dropedge_gcn/cora/depth_8_dropedge_02.yaml

# Group 3: 8-layer mitigation (PubMed)
echo "[5/18] Residual GCN PubMed depth 8..."
$RUN_CMD config/config_test/residual_gcn/pubmed/depth_8.yaml

echo "[6/18] DropEdge GCN PubMed depth 8..."
$RUN_CMD config/config_test/dropedge_gcn/pubmed/depth_8_dropedge_02.yaml

# Group 4: Label budget PubMed
echo "[7/18] GCN PubMed label budget 5..."
$RUN_CMD config/config_test/gcn/pubmed/label_budget_5.yaml

echo "[8/18] GCN PubMed label budget 10..."
$RUN_CMD config/config_test/gcn/pubmed/label_budget_10.yaml

# Group 5: Rewiring on Cora (small graph, fast)
echo "[9/18] GCN Cora curvature rewire..."
$RUN_CMD config/config_test/gcn/cora/curvature_rewire.yaml

echo "[10/18] GCN Cora k-hop rewire..."
$RUN_CMD config/config_test/gcn/cora/khop_rewire.yaml

# Group 6: Multi-seed (Cora baseline)
echo "[11/18] GCN Cora baseline seed 123..."
$RUN_CMD config/config_test/gcn/cora/baseline_seed123.yaml

echo "[12/18] GCN Cora baseline seed 456..."
$RUN_CMD config/config_test/gcn/cora/baseline_seed456.yaml

# Group 7: Multi-seed (Cora depth 8)
echo "[13/18] GCN Cora depth 8 seed 123..."
$RUN_CMD config/config_test/gcn/cora/depth_8_seed123.yaml

echo "[14/18] GCN Cora depth 8 seed 456..."
$RUN_CMD config/config_test/gcn/cora/depth_8_seed456.yaml

# Group 8: Rewiring sweep (larger graphs)
echo "[15/18] GCN Amazon-Computers k-hop conservative..."
$RUN_CMD config/config_test/gcn/amazon-computers/khop_rewire_conservative.yaml

echo "[16/18] GCN Amazon-Computers curvature aggressive..."
$RUN_CMD config/config_test/gcn/amazon-computers/curvature_rewire_aggressive.yaml

echo "[17/18] GCN Coauthor-CS k-hop conservative..."
$RUN_CMD config/config_test/gcn/coauthor-cs/khop_rewire_conservative.yaml

echo "[18/18] GCN Coauthor-CS curvature aggressive..."
$RUN_CMD config/config_test/gcn/coauthor-cs/curvature_rewire_aggressive.yaml

echo "============================================"
echo "All experiments completed!"
echo "============================================"
