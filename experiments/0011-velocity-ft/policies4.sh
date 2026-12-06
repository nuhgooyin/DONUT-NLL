#!/bin/bash -l
#SBATCH --job-name=0011-eval-policies
#SBATCH --nodes=1
#SBATCH --time=0-04:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
# TamIA allocates whole 4-GPU nodes: array task G runs chunks 4G..4G+3 of CHUNKS at once, one per
# GPU, with the same commands as slurm/policies_array.sh. CHUNKS (default 16) must be 4 x array size.
# Usage (from the repo root):
#   sbatch <whole-node prefix> --array=0-3 [--export=ALL,TRADIE_DIR=...,TUNE_...] \
#       policies4.sh <samples.pkl> <gt.pkl> <work_dir>
# Then slurm/merge_eval.sh <work_dir> (same TRADIE_DIR) scores the merged predictions.
# Disk: each split is a full copy of the samples (~11 GB). CHUNK_SRC=<other work_dir> reuses that
# run's chunks instead of splitting again (its GT chunks are copied here for merge_eval.sh), and
# CLEANUP_SRC=1 then deletes each sample chunk from CHUNK_SRC once its policies are done.
set -euo pipefail
ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=$SLURM_SUBMIT_DIR
TRADIE_DIR=${TRADIE_DIR:-$REPO_DIR/../TraDiE-policies}
SAMPLES=$(realpath "$1"); GT=$(realpath "$2"); WORK=$(realpath -m "$3")
SRC=$(realpath -m "${CHUNK_SRC:-$WORK}")
G=$SLURM_ARRAY_TASK_ID; N=${CHUNKS:-16}
module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
mkdir -p "$WORK/logs" "$WORK/chunks"
echo "TRADIE_DIR=$TRADIE_DIR TUNE_PI=${TUNE_PI:-} TUNE_POLICIES=${TUNE_POLICIES:-} chunks $((4 * G))-$((4 * G + 3)) of $N from $SRC"

run_chunk() {   # <chunk index> <gpu>
    local i=$1 chunk gt
    export CUDA_VISIBLE_DEVICES=$2
    chunk=$(printf '%s/chunks/chunk%03d.pkl' "$SRC" "$i"); gt=$(printf '%s/chunks/gt%03d.pkl' "$WORK" "$i")
    if [ "$SRC" = "$WORK" ]; then
        python "$REPO_DIR/slurm/tradie_chunks.py" split "$SAMPLES" "$GT" "$WORK" "$i" "$N"
    else
        cp "$(printf '%s/chunks/gt%03d.pkl' "$SRC" "$i")" "$gt"
    fi
    (cd "$TRADIE_DIR" && python apply_policies.py --gt_path "$gt" --sample_path "$chunk" \
        --pred_dir "$WORK/preds" --dataset waymo)
    if [ "${CLEANUP_SRC:-0}" = 1 ] && [ "$SRC" != "$WORK" ]; then rm -f "$chunk"; echo "deleted $chunk"; fi
}
pids=()
for k in 0 1 2 3; do
    i=$((4 * G + k))
    run_chunk "$i" "$k" > "$WORK/logs/chunk$(printf %03d "$i").log" 2>&1 &
    pids+=($!)
done
fail=0
for k in 0 1 2 3; do
    i=$((4 * G + k))
    if wait "${pids[$k]}"; then echo "chunk $i: done"; else echo "chunk $i: FAILED (see $WORK/logs)"; fail=1; fi
done
exit $fail
