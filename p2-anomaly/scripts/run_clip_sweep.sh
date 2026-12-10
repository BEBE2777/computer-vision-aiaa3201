#!/bin/bash
# CLIP layer sweep at 448 (pilot: which block carries usable dense features?)
set -u
cd . || exit 1
PY=python
export OMP_NUM_THREADS=1 DINOV2_HUB_DIR=third_party/dinov2 MPLBACKEND=Agg PYTHONUNBUFFERED=1
CACHE=cache/featcache32
OUT=results/part3
LOG=results/part3/clip_layer_sweep.log
: > "$LOG"

for L in 6 9; do
  echo "########## clip448_L$L ##########" >> "$LOG"
  $PY run_grid.py --name "smoke_clip448_L$L" --cache "$CACHE" --out "$OUT" --force \
      --backbone clip --resolution 448 --no_mask --layers $L \
      --shots 1 --seeds 0 --categories candle capsules >> "$LOG" 2>&1
  echo "exit=$? for L$L" >> "$LOG"
done

echo "ALL_SWEEP_DONE" >> "$LOG"
touch results/part3/SWEEP_DONE
