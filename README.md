# AIAA3201 Computer Vision — Project 2

Few-shot industrial visual anomaly detection on the VisA dataset.

Coursework repository: assignment briefs, the Project 2 implementation, and the scripts used
to run it on a remote GPU server.

## Repository layout

```
.
├── Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf   # assignment brief
├── project_AIAA3201_reminder.pdf                                 # submission notes
└── p2-anomaly/
    ├── prepare_visa.py            # build the VisA 1cls layout from the official split CSV
    ├── run_part1_template.py      # Part 1 — classical template-difference baseline
    ├── run_grid.py                # cached grid runner for Part 2 / Part 3 configurations
    ├── eval_maps.py               # pixel-level evaluation from stored patch-distance maps
    ├── make_tables.py             # collect per-run metrics into report tables
    ├── debug_template.py          # qualitative montage for the Part 1 failure analysis
    ├── code/
    │   └── anomalydino/           # AnomalyDINO (DINOv2 ViT-S/14, k-NN patch scoring) +
    │                              #   run_anomalydino.py, patched for the calibration split
    ├── src/
    │   ├── p2common.py            # shared dataset / metric code — one evaluator for all methods
    │   └── ad_core.py             # cached, layer-aware re-implementation of AnomalyDINO scoring
    ├── scripts/                   # remote bootstrap, DINOv2 prefetch, Part 2 sweep
    └── results/                   # run outputs (git-ignored)
```

## What each part does

The final report studies a controlled DINOv2/CLIP encoder comparison, calibrated
score-level fusion, and a separate Qwen2-VL image-level branch. The multi-block grid
below is an additional experiment, not the final report's main fusion result.
For the visual fusion scripts and recorded results see
[`p2-anomaly/results/part3/fusion/`](p2-anomaly/results/part3/fusion/) and
[`p2-anomaly/scripts/`](p2-anomaly/scripts/). The Qwen protocol, evaluation scripts,
predictions and reproducibility notes are in
[`results/extensions/qwen/`](results/extensions/qwen/); its scores do not provide a
pixel-level heatmap. The final report and a guide to the supporting project notes are in
[`docs/part3/`](docs/part3/).

For a same-image qualitative comparison of the template baseline, AnomalyDINO and CLIP, see
[`five_case_method_comparison.png`](docs/part3/report/figures/five_case_method_comparison.png).
The figure uses archived, score-verified DINOv2/CLIP maps. To regenerate it, first rebuild
those maps from cached features with `scripts/rebuild_case_maps_from_cache.py`, then run
`scripts/make_five_method_panel.py`; neither step changes the source cache.

| Part | Method | Entry point |
|---|---|---|
| 1 | Template difference: `0.5·abs(dI) + 0.5·(1−SSIM)` against the closest reference, Gaussian-smoothed, top-1 % mean pooling; ECC alignment available as an ablation (`--align ecc`) | `run_part1_template.py` |
| 2 | Reproduce AnomalyDINO: DINOv2 ViT-S/14, 448 px, agnostic preprocessing, 6 VisA categories, shots {1,2,4,8}, seeds {0,1,2} | `scripts/run_part2.sh` |
| 3 | Controlled DINOv2/CLIP comparison and calibrated image-score fusion; Qwen2-VL is a separate image-level branch | `scripts/run_e1_full.sh`, `scripts/fuse_sweep.py`, `results/extensions/qwen/` |

All three parts are scored by the **same** code in `src/p2common.py` so that the comparison is
apples-to-apples. Pixel-level AUROC is computed on maps resampled to 448×448 for every method.

## Setup

Python 3.10+ with the packages in `code/anomalydino/requirements.txt` (torch, torchvision,
opencv-python, scikit-image, scipy, numpy, matplotlib, tqdm, pandas).

```bash
pip install -r p2-anomaly/code/anomalydino/requirements.txt
```

DINOv2 weights are pulled through `torch.hub`. On hosts that cannot reach `github.com`
reliably, run `bash p2-anomaly/scripts/fetch_dinov2.sh` once to clone the repo and pre-fetch
the ViT-S/14 checkpoint, then point `DINOV2_HUB_DIR` at the clone.

## Data

`third_party/` is not tracked in this repository. The evaluation needs the VisA split CSVs and
the `1cls` preparation utility from Amazon Science's SPot-the-Difference release:

```bash
git clone --depth 1 https://github.com/amazon-science/spot-diff.git p2-anomaly/third_party/spot-diff
```

Then download `VisA_20220922.tar` (see that repository's README) and build the layout:

```bash
python p2-anomaly/prepare_visa.py \
    --csv  <VisA>/split_csv/1cls.csv \
    --src  <VisA_root> \
    --dst  <out_dir>/VisA_pytorch/1cls
```

`prepare_visa.py` symlinks images by default (masks are copied, since they get binarised) to
avoid duplicating ~0.7 GB. Only the six Project 2 categories are linked: `candle`, `capsules`,
`cashew`, `chewinggum`, `fryum`, `pipe_fryum`.

## Running

Run from inside `p2-anomaly/`:

```bash
# Part 1 — template baseline (6 categories x shots {1,2,4,8} x seeds {0,1,2})
python run_part1_template.py --data_root <VisA_pytorch>/1cls --out results/part1_template --align none
# alignment ablation on one category
python run_part1_template.py --data_root <VisA_pytorch>/1cls --out results/part1_template --categories candle --shots 1 --seeds 0 --align ecc

# Part 2 — official AnomalyDINO sweep (see scripts/run_part2.sh for the full command line)
bash scripts/run_part2.sh calib20

# Part 2 — pixel-level metrics from the stored patch-distance maps
python eval_maps.py --run results_VisA/dinov2_vits14_448/1-shot_preprocess=agnostic_calib20

# Part 3 — multi-block fusion grid
# Additional exploration, not the report's score-level fusion:
python run_grid.py --name fuse_L6_9_12 --layers 6 9 12 --fusion late_z

# Collect metrics into report tables
python make_tables.py --root . --part2 calib20 --part1 align=none --out results/tables
```

The 20 normal training images per category used for the OK/NG threshold are held out of the
reference pool (`--calib_exclude 20`) in both Part 1 and Part 2, so the two methods sample
exactly the same reference images for a given (shot, seed).

### Reproduce the report's visual score fusion from saved scores

This runs on CPU and needs NumPy, not a GPU or the VisA images. From `p2-anomaly/`:

```bash
python scripts/score_fusion.py --selftest
python scripts/fuse_sweep.py --scores results/part3/scores --shots 1 2 4 --seeds 0 1 2 --out /tmp/aiaa3201_fusion_check --tag verification
python scripts/four_category_sensitivity.py
```

The nine saved cells cover 1/2/4-shot; 8-shot per-image dumps are not included. The
archived report is in `results/part3/fusion/dinov2_clip_9cells.md`. The four-category
calculation is a post-hoc sensitivity analysis, not an independent test. The E1 grid and
heatmap-generation scripts require the VisA data, model weights and a configured runtime;
the historical shell scripts contain machine-specific paths and must be adapted. Qwen's
7B held-out protocol and results are in `../results/extensions/qwen/confirm_full_v4/`.
Its 696-image subset and image-only output must not be confused with the 960-image visual
grid or pixel heatmaps. The original experiments used an RTX A6000; they have not been
rerun as part of this README check.

To reproduce the supplementary five-case candle comparison, obtain the VisA 1cls images,
masks, the 1-shot feature cache, and the archived score dumps. From `p2-anomaly/`, first
rebuild the DINOv2/CLIP maps; the script checks each reconstructed image score against its
archived prediction before writing any map:

```bash
python scripts/rebuild_case_maps_from_cache.py \
  --cache <FEATURE_CACHE> --scores results/part3/scores --out <VERIFIED_MAP_DIR>
python scripts/make_five_method_panel.py \
  --data-root <VisA_pytorch>/1cls --maps <VERIFIED_MAP_DIR> \
  --out docs/part3/report/figures/five_case_method_comparison.png
```

The panel compares the input and ground-truth mask with the template, DINOv2 and CLIP maps.
The template uses a centre crop; the visual encoders use full-frame maps. The five candle
cases illustrate different decision outcomes and are not a representative estimate of
detection performance. Per-map contrast is scaled independently for display.

## Notes

- `scripts/remote_setup.sh` and `scripts/run_part2.sh` are launch examples from the original
  shared-server setup. Check their environment variables and paths before using them elsewhere.
- New run outputs may be ignored by Git; selected metrics, score dumps and figures are
  archived under `p2-anomaly/results/` and `results/` in the repository.
