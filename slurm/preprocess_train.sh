#!/bin/bash -l
#SBATCH --job-name=donut-nll-preprocess-train
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-03:00
#SBATCH --array=0-9
#SBATCH --output=slurm_logs/%x-%A_%a.out
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line:
# see CLUSTER_RUNBOOK.md section 2 for the SB_GPU / SB_CPU prefix of each cluster.
# Preprocess raw Waymo training TFRecords into data/waymo/processed/train, one slice of files per
# array task (task i takes the files whose shard number % N == i). Rerunning a failed task is safe but not
# incremental: preprocess_waymo.py only skips work when the whole split is already processed, so a
# rerun reprocesses (overwrites) every scene in that task's files.
# Usage (from repo root): $SB_CPU slurm/preprocess_train.sh
# Overrides (pass with --export=ALL,...): RAW_DIR (default data/waymo/raw/training),
#   PROCESSED_DIR (default data/waymo/processed/train), CHUNKS (task count when rerunning a subset,
#   e.g. --array=3,7 --export=ALL,CHUNKS=10), DELETE_RAW=1 (delete this task's raw files after it
#   succeeds; for clusters without room for raw + processed).
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
RAW_DIR=$(realpath "${RAW_DIR:-$REPO_DIR/data/waymo/raw/training}")
PROCESSED_DIR=$(realpath -m "${PROCESSED_DIR:-$REPO_DIR/data/waymo/processed/train}")
I=$SLURM_ARRAY_TASK_ID; N=${CHUNKS:-$SLURM_ARRAY_TASK_COUNT}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"

# This task's slice of the raw files, linked into a private directory. Files are assigned by their
# shard number (training.tfrecord-NNNNN-of-01000: task NNNNN % N), not by position in a listing,
# because with DELETE_RAW=1 tasks that start later see fewer files and positions would shift.
mapfile -t ALL < <(ls "$RAW_DIR" | grep 'tfrecord' | sort)
TASK_DIR="$RAW_DIR/.task_$I"
rm -rf "$TASK_DIR" && mkdir -p "$TASK_DIR"
MINE=()
for f in "${ALL[@]}"; do
    shard=$(echo "$f" | sed -E 's/.*tfrecord-0*([0-9]+)-of-.*/\1/')
    if (( shard % N == I )); then
        ln -s "$RAW_DIR/$f" "$TASK_DIR/"
        MINE+=("$f")
    fi
done
echo "task $I/$N: ${#MINE[@]} of ${#ALL[@]} raw files"

mkdir -p "$PROCESSED_DIR"
cd "$REPO_DIR/preprocess"
python preprocess_waymo.py --splits train --raw_dir "$TASK_DIR" --processed_dir "$PROCESSED_DIR" \
    --num_workers "$SLURM_CPUS_PER_TASK"
rm -rf "$TASK_DIR"
echo "processed train scenes (all tasks so far): $(ls "$PROCESSED_DIR" | wc -l)"

if [ "${DELETE_RAW:-0}" = 1 ]; then
    for f in "${MINE[@]}"; do rm -f "$RAW_DIR/$f"; done
    echo "deleted ${#MINE[@]} raw files"
fi
