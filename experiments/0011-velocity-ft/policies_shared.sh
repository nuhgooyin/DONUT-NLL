#!/bin/bash -l
#SBATCH --job-name=0011-policies
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-03:00
#SBATCH --array=0-15
#SBATCH --output=slurm_logs/%x-%A_%a.out
# slurm/policies_array.sh (one chunk per array task, same commands), plus a way to save disk:
# CHUNK_SRC=<other work_dir> reuses that run's sample chunks instead of splitting the samples again
# (each split is a full ~11 GB copy); its GT chunk is copied here for merge_eval.sh. CLEANUP_SRC=1
# then deletes each reused sample chunk once its policies are done. Submit such a run with
# --dependency=afterok on the run that made the chunks, and the same array size.
# Usage (from repo root): sbatch slurm/... policies_shared.sh <samples.pkl> <gt.pkl> <work_dir>
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
TRADIE_DIR=${TRADIE_DIR:-$REPO_DIR/../TraDiE-policies}
SAMPLES=$(realpath "$1"); GT=$(realpath "$2"); WORK=$(realpath -m "$3")
SRC=$(realpath -m "${CHUNK_SRC:-$WORK}")
I=$SLURM_ARRAY_TASK_ID; N=${CHUNKS:-$SLURM_ARRAY_TASK_COUNT}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
echo "TRADIE_DIR=$TRADIE_DIR TUNE_PI=${TUNE_PI:-} TUNE_POLICIES=${TUNE_POLICIES:-} chunk $I of $N from $SRC"

CHUNK=$(printf '%s/chunks/chunk%03d.pkl' "$SRC" "$I"); CHUNK_GT=$(printf '%s/chunks/gt%03d.pkl' "$WORK" "$I")
if [ "$SRC" = "$WORK" ]; then
    python "$REPO_DIR/slurm/tradie_chunks.py" split "$SAMPLES" "$GT" "$WORK" "$I" "$N"
else
    mkdir -p "$WORK/chunks"
    cp "$(printf '%s/chunks/gt%03d.pkl' "$SRC" "$I")" "$CHUNK_GT"
fi

cd "$TRADIE_DIR"
python apply_policies.py --gt_path "$CHUNK_GT" --sample_path "$CHUNK" --pred_dir "$WORK/preds" --dataset waymo

if [ "${CLEANUP_SRC:-0}" = 1 ] && [ "$SRC" != "$WORK" ]; then rm -f "$CHUNK"; echo "deleted $CHUNK"; fi
