# Part 3: controlled visual and multimodal experiments

These archives support the final report at `../../../docs/part3/report/main.pdf`. The main visual
comparison uses a matched protocol on six VisA categories, 960 test images, shots {1, 2, 4,
8}, and seeds {0, 1, 2}. Qwen is a separate image-level branch evaluated on a 696-image
holdout; it does not produce pixel heatmaps.

| File | Contents |
|---|---|
| `e1_pilot.md` | Pilot settings and the CLIP configuration-selection caveat |
| `e1_full.md` | DINOv2/CLIP grid results, per-category differences, and error analysis |
| `tables.md`, `metrics.json` | Aggregated image/pixel AUROC metrics |
| `scores/` | Per-image score dumps and archived 1-shot/seed-0 cases |
| `error_taxonomy.md`, `error_cases.csv` | Crossed decisions for the two visual arms |
| `fusion/` | Calibration-based score-fusion sweep across nine cells |
| `bench_t6/bench_report.md` | Batch-1 latency and memory benchmark with six CPU threads |
| `figs/` | AUROC curves, per-category chart, two-arm heatmap panel, pipeline diagram |

The five-case figure comparing template, AnomalyDINO and CLIP is in
`../../../docs/part3/report/figures/five_case_method_comparison.png`; its score sidecar is alongside
it. DINOv2/CLIP maps were reconstructed from cached features and verified against the
archived image-level scores before plotting. Raw feature caches, weights and full-resolution
anomaly maps are not included. Use `../../scripts/rebuild_case_maps_from_cache.py` and
`../../scripts/make_five_method_panel.py` to regenerate the supplementary comparison.

## Interpretation notes

- The CLIP layer and framing were selected using pilot test metrics on candle and capsules;
  the full-grid comparison is therefore not fully independent. This is disclosed in the
  report and `e1_pilot.md`.
- The four-category fusion sensitivity calculation is post hoc, not a new confirmatory test.
- Qwen's 696-image results and exploratory Qwen/DINOv2 fusion are documented separately in
  `../../../results/extensions/qwen/` and must not be conflated with the 960-image visual
  evaluation.
