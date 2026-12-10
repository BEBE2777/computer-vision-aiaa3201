#!/bin/bash
# ARCHIVED: historical AIAA3201 P2 run script; all required cells are now complete.
# Do not launch on a shared GPU without adapting paths and obtaining a slot.
# Runs as student, writes into a self-owned tree; reads courseuser assets read-only.
set -u
WORK=${SCRATCH_ROOT:-/tmp/aiaa3201_student}
cd "$WORK" || exit 1
export DINOV2_HUB_DIR=third_party/dinov2
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export HOME=${PROJECT_HOME:-$HOME}

PY=python
SC=./code/anomalydino/run_anomalydino.py
TAG=calib20r2
LOGD="$WORK/logs"
mkdir -p "$LOGD"

COMMON="--dataset VisA --model_name dinov2_vits14 --data_root data/VisA_pytorch/1cls --preprocess agnostic --resolution 448 --calib_exclude 20 --eval_clf --no-eval_segm --faiss_on_cpu --warmup_iters 3 --refs_dump --tag $TAG"

stamp() { date '+%F %T'; }

runone() {
  name=$1; shift
  echo "[$(stamp)] START $name :: $*" >> "$LOGD/driver.log"
  $PY $SC $COMMON "$@" > "$LOGD/$name.log" 2>&1
  rc=$?
  echo "[$(stamp)] END   $name rc=$rc" >> "$LOGD/driver.log"
  df -h "$WORK" | tail -1 >> "$LOGD/driver.log"
}

echo "[$(stamp)] driver start user=$(id -un) tag=$TAG work=$WORK" >> "$LOGD/driver.log"

# 1) missing seed-0 cell, keep example plots as requested
runone part2_4shot_seed0 --shots 4 --num_seeds 1 --just_seed 0 --save_examples

# 2) all missing seed-1 cells, no example plots (save space)
runone part2_seed1 --shots 1 2 4 8 --num_seeds 1 --just_seed 1 --no-save_examples

# 3) all missing seed-2 cells
runone part2_seed2 --shots 1 2 4 8 --num_seeds 1 --just_seed 2 --no-save_examples

echo "[$(stamp)] ALL DONE" >> "$LOGD/driver.log"
touch "$LOGD/ALL_DONE"
