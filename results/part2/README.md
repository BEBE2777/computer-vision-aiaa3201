# Part 2: official AnomalyDINO results

Archived metrics for the official AnomalyDINO pipeline on the six object-centric categories
of VisA. The configuration uses DINOv2 ViT-S/14 at 448 px, agnostic preprocessing with the
official PCA foreground mask, a 20-normal-image calibration split, and shots {1, 2, 4, 8} ×
seeds {0, 1, 2}.

## Macro AUROC (%)

| Shots | Image AUROC (mean ± seed s.d.) | Pixel AUROC (mean ± seed s.d.) |
|---:|---:|---:|
| 1 | 94.61 ± 0.84 | 98.08 ± 0.05 |
| 2 | 95.33 ± 0.46 | 98.22 ± 0.07 |
| 4 | 96.15 ± 0.40 | 98.36 ± 0.03 |
| 8 | 96.62 ± 0.57 | 98.47 ± 0.01 |

## Files

- `summary_all_shots_seeds.csv` / `.json`: the 12 shot/seed cells and per-category results.
- `eval448_*shot_seed*.json`: per-cell image and pixel metrics.
- `refs/`: exact reference filenames for each shot/seed/category.
- `args/`: archived run configuration and preprocessing metadata.
- `selected_heatmaps/`: selected qualitative maps.

The raw VisA images, masks, weights, feature caches and anomaly maps are excluded. This
archive contains evaluation metrics and reference metadata only; the full score comparison
and known CLIP selection limitation are discussed in `../../docs/part3/report/main.pdf`.

## Reproduction

Prepare VisA and install dependencies as described in `p2-anomaly/README.md`. From
`p2-anomaly/`, set `VISA_ROOT` to the prepared `VisA_pytorch/1cls` directory and set
`DINOV2_HUB_DIR` to a local DINOv2 clone with the official checkpoint available, then run:

```bash
python code/anomalydino/run_anomalydino.py \
  --dataset VisA --model_name dinov2_vits14 \
  --data_root "$VISA_ROOT" --preprocess agnostic --resolution 448 \
  --shots 1 2 4 8 --num_seeds 3 --calib_exclude 20 \
  --eval_clf --no-eval-segm --faiss_on_cpu --warmup_iters 3
```

Pixel AUROC is recomputed from saved maps with `p2-anomaly/eval_maps.py`. The archived
server paths and run logs are not needed to reproduce the reported metrics.
