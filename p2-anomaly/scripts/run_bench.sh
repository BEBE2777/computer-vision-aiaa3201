#!/bin/bash
# Measure per-image latency + peak GPU memory for both visual arms (brief 6.2).
# Run AFTER the E1 grids are done; nothing here touches the feature cache or results.
#
#   scp scripts/bench_inference.py scripts/run_bench.sh courseuser@COURSE_SERVER_HOST:10084:aiaa3201_p2/scripts/
#   ssh ... 'cd aiaa3201_p2 && bash scripts/run_bench.sh'
#
# Output: results/part3/bench/bench_report.md  (table for the paper) + per-run JSON.
# The directory is under /tmp, so copy it back before the node restarts.
cd . || exit 1
PY=python
OUT=results/part3/bench
LOG=$OUT/run_bench.log
mkdir -p "$OUT"
: > "$LOG"

DATA=${VISA_ROOT:-data/VisA_pytorch/1cls}
if [ ! -d "$DATA" ]; then
    echo "VisA not found; set VISA_ROOT to the prepared dataset directory" | tee -a "$LOG" >&2
    exit 1
fi

export DINOV2_HUB_DIR=third_party/dinov2 PYTHONUNBUFFERED=1

echo "########## DINOv2 ViT-S/14 @448 L12 (no mask, E1 arm) ##########" >> "$LOG"
$PY scripts/bench_inference.py --backbone dinov2 --model dinov2_vits14 \
    --resolution 448 --layers 12 --data_root "$DATA" --n_per_cat 30 --passes 2 \
    --out "$OUT" >> "$LOG" 2>&1
echo "exit=$? dinov2_nomask" >> "$LOG"

echo "########## DINOv2 ViT-S/14 @448 L12 (masked query, Part 2 deployed path) ##########" >> "$LOG"
$PY scripts/bench_inference.py --backbone dinov2 --model dinov2_vits14 \
    --resolution 448 --layers 12 --query_mask --data_root "$DATA" \
    --n_per_cat 30 --passes 2 --out "$OUT" >> "$LOG" 2>&1
echo "exit=$? dinov2_qmask" >> "$LOG"

echo "########## CLIP ViT-B/16 @448 L9 short_edge (E1 arm) ##########" >> "$LOG"
$PY scripts/bench_inference.py --backbone clip --model ViT-B/16 \
    --resolution 448 --layers 9 --clip_resize_mode short_edge \
    --clip_download_root models/clip \
    --data_root "$DATA" --n_per_cat 30 --passes 2 --out "$OUT" >> "$LOG" 2>&1
echo "exit=$? clip" >> "$LOG"

$PY scripts/bench_inference.py --report "$OUT" >> "$LOG" 2>&1
echo "BENCH_DONE" >> "$LOG"
touch "$OUT/BENCH_DONE"
tail -40 "$LOG"
