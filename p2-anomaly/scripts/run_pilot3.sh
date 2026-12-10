#!/bin/bash
# Pilot round 3: layer + native-resolution checks under the controlled short_edge prep.
cd . || exit 1
PY=python
export OMP_NUM_THREADS=1 DINOV2_HUB_DIR=third_party/dinov2 MPLBACKEND=Agg PYTHONUNBUFFERED=1
CACHE=cache/featcache32
OUT=results/part3
LOG=results/part3/pilot3.log
: > "$LOG"

one () {
  name="$1"; shift
  echo "########## $name ##########" >> "$LOG"
  $PY run_grid.py --name "$name" --cache "$CACHE" --out "$OUT" --force \
      --shots 1 --seeds 0 --categories candle capsules "$@" >> "$LOG" 2>&1
  echo "exit=$?" >> "$LOG"
}

one pilot_clip448_shorde_L6  --backbone clip --resolution 448 --no_mask --layers 6 --clip_resize_mode short_edge
one pilot_clip224_shorde_L9  --backbone clip --resolution 224 --no_mask --layers 9 --clip_resize_mode short_edge

echo "########## anisotropy ##########" >> "$LOG"
$PY scripts/probe_feature_anisotropy.py >> "$LOG" 2>&1

echo "ALL_PILOT3_DONE" >> "$LOG"
touch results/part3/PILOT3_DONE
