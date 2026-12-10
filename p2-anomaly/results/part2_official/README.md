# Official AnomalyDINO reproduction artifacts

This directory archives the official-code Part 2 runs and their lightweight metrics. The
per-shot/seed aggregate and the project-level summary are in [`../../../results/part2/`](../../../results/part2/).
The corresponding cached-runner parity report is `parity_report.md`.

## Main result

On the six object-centric VisA categories, official AnomalyDINO (DINOv2 ViT-S/14, 448 px,
agnostic preprocessing with its PCA foreground mask) reaches image AUROC 94.61 / 95.33 /
96.15 / 96.62 for 1 / 2 / 4 / 8 shots. Pixel AUROC is 98.08 / 98.22 / 98.36 / 98.47.
Each value is the mean over seeds 0, 1 and 2; per-cell results and standard deviations are
archived in `agg/` and `../../../results/part2/`.

## Contents and provenance

- `agg/`: the 12 shot/seed cells and the aggregate table.
- `raw_runs/`: lightweight arguments, references and metrics for the archived runs.
- `scripts/`: historical orchestration and evaluation helpers.
- No VisA images, ground-truth masks, model weights, feature caches or raw anomaly maps are
  included. Machine-specific paths in archived run metadata are not required to interpret
  the metrics; use `VISA_ROOT`, `DINOV2_HUB_DIR` and local output/cache directories when
  reproducing on a different host.

## Reproduction outline

Install the dependencies in `../../code/anomalydino/requirements.txt`, prepare the VisA
1-class layout as described in `../../README.md`, and run from `p2-anomaly/`:

```bash
python code/anomalydino/run_anomalydino.py \
  --dataset VisA --model_name dinov2_vits14 \
  --data_root "$VISA_ROOT" --preprocess agnostic --resolution 448 \
  --shots 1 2 4 8 --num_seeds 3 --calib_exclude 20 \
  --eval_clf --no-eval-segm --faiss_on_cpu --warmup_iters 3
```

`VISA_ROOT` must point to the prepared `VisA_pytorch/1cls` directory. Follow the shared-GPU
provider's current storage and scheduling rules; the archived commands are historical and
should not be copied with machine-specific paths.
