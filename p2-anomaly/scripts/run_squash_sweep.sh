#!/bin/bash
# CLIP squash-preprocessing layer sweep (L6, L12) to finalise the frozen E1 config.
set -u
cd . || exit 1
PY=python
export OMP_NUM_THREADS=1 DINOV2_HUB_DIR=third_party/dinov2 MPLBACKEND=Agg PYTHONUNBUFFERED=1
CACHE=cache/featcache32
OUT=results/part3
LOG=results/part3/squash_sweep.log
: > "$LOG"

for L in 6 12; do
  echo "########## clip448_L$L_squash ##########" >> "$LOG"
  $PY run_grid.py --name "smoke_clip448_L${L}_squash" --cache "$CACHE" --out "$OUT" --force \
      --backbone clip --resolution 448 --no_mask --layers $L --clip_resize_mode squash \
      --shots 1 --seeds 0 --categories candle capsules >> "$LOG" 2>&1
  echo "exit=$? for L$L squash" >> "$LOG"
done

echo "ALL_SQUASH_DONE" >> "$LOG"
touch results/part3/SQUASH_DONE
