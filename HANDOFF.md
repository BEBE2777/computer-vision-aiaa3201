# Project handoff

The final Project 2 report and its reproducibility notes are in
[`docs/part3/report/`](docs/part3/report/). The current experiment summaries and archived
metrics are under [`p2-anomaly/results/`](p2-anomaly/results/) and [`results/`](results/).
Older planning notes under `docs/part3/` are historical; use the final report and the
corresponding result files as the authoritative account.

## Reproduction environment

The experiments were run on a shared NVIDIA RTX A6000. Dataset, model weights, and feature
caches are intentionally not included. Follow `p2-anomaly/README.md` to prepare VisA and
configure local paths. GPU launch scripts are examples from the original course environment;
set their environment variables for your machine before running them, and do not terminate
processes you do not own on a shared server.

## Key results

- The official AnomalyDINO reproduction matches the cached implementation across all 72
  category/shot/seed cells after fixing split-aware cache keys and using float32 cached features.
- The controlled DINOv2/CLIP comparison, score-fusion analysis, and Qwen image-level branch
  are summarized in the final report. CLIP configuration selection used pilot test metrics,
  and the report discloses this threat to independence.
- No VisA dataset, model weights, feature caches, or credentials belong in this repository.
