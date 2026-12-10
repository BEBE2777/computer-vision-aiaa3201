# Qwen2-VL extension

This is a separate, image-level branch. It produces anomaly scores and OK/NG decisions, not
pixel-level heatmaps. The main report uses the frozen forced-choice protocol in
[`confirm_full_v4/`](confirm_full_v4/) on the 696-image holdout and reports its comparison
with the visual methods. Reference-seed stability is documented in
[`stability_v5/`](stability_v5/).

## Which results to use

- `confirm_full_v4/REPORT_V4.md` and `qwen_fc_conf_heldout_v4.md`: report protocol and
  held-out scores.
- `stability_v5/REPORT_V5.md`: additional reference-seed and shot-count stability analysis.
- `confirm_full_v4/fusion_qwen_dino_exploratory_v4.md`: explicitly post-hoc Qwen/DINOv2
  fusion; do not present this as an independent confirmation.
- `confirm_pilot_v3/`, `v2_pilot/`, and `REPORT_QWEN_PILOT.md`: earlier pilot work, not the
  final holdout result.

The Qwen holdout overlaps across reference-seed stability runs; those runs measure stability,
not independent replication. The cashew recall is weak, and model-inference cost is much
higher than the visual branches. See the final report's threats-to-validity section before
interpreting the point-estimate advantage as a deployment claim.

## Reproduction notes

The main runner uses these environment variables:

- `QWEN_WORK_DIR`: workspace for local checkpoints, prompts and reference archives (default
  `qwen_work`). Place the 2B/7B checkpoints in `qwen2vl2b_local/` or `qwen2vl7b_local/`.
- `VISA_ROOT`: prepared VisA `1cls` dataset root (default `$QWEN_WORK_DIR/data/VisA_pytorch/1cls`).
- `QWEN_REFS_DIR`: parent of the shot/seed reference archives (default
  `$QWEN_WORK_DIR/refs_archive`).
- `QWEN_SEED0_REFS_DIR`: 1-shot/seed-0 references used by the earlier manifest builders
  (default `$QWEN_WORK_DIR/refs_archive/1shot_seed0`).
- `QWEN_PROMPT_PATH`: prompt file (default `$QWEN_WORK_DIR/prompt_v1.txt`).
- `QWEN_MODEL_DIR`: local checkpoint path for the synthetic smoke and CPU feasibility scripts.

The optional SSH helpers also require `COURSE_SERVER_HOST`, `COURSE_SERVER_USER`, and
`GPU_PASS`; they read these at runtime, store no credentials, and reject unknown SSH host
keys. They are not needed to inspect the archived predictions and metrics.
