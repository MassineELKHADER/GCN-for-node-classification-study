# Config Test Suite

This folder contains the course-validation experiment suite described in
`proposal.tex`.

Layout:

- `mlp/<dataset>/`: feature-only baselines
- `gcn/<dataset>/`: vanilla GCN baselines, depth studies, label-budget studies,
  and rewiring studies
- `gat/<dataset>/`: attention-based architectural baselines
- `residual_gcn/<dataset>/`: deeper residual GCN comparisons
- `dropedge_gcn/<dataset>/`: deeper DropEdge comparisons

Each config is standalone and writes to its own output directory under
`results/config_test/` to avoid collisions between experiments that share the
same model depth and hidden size.
