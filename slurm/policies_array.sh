#!/bin/bash -l
#SBATCH --job-name=donut-nll-policies
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-03:00
#SBATCH --array=0-15
#SBATCH --output=slurm_logs/%x-%A_%a.out
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line:
# see CLUSTER_RUNBOOK.md section 2 for the SB_GPU / SB_CPU prefix of each cluster.
# Apply TraDiE policies to one chunk of a samples pickle (one array task per chunk).
# Usage (from repo root): sbatch slurm/policies_array.sh <samples.pkl> <gt.pkl> <work_dir>
# Then: sbatch --dependency=afterok:<jobid> slurm/merge_eval.sh <work_dir>
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
TRADIE_DIR=${TRADIE_DIR:-$REPO_DIR/../TraDiE-policies}
SAMPLES=$(realpath "$1"); GT=$(realpath "$2"); WORK=$(realpath -m "$3")
# CHUNKS overrides the chunk count when rerunning a subset, e.g. --array=4,9 --export=ALL,CHUNKS=16
I=$SLURM_ARRAY_TASK_ID; N=${CHUNKS:-$SLURM_ARRAY_TASK_COUNT}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"

python "$REPO_DIR/slurm/tradie_chunks.py" split "$SAMPLES" "$GT" "$WORK" "$I" "$N"
CHUNK=$(printf '%s/chunks/chunk%03d.pkl' "$WORK" "$I"); CHUNK_GT=$(printf '%s/chunks/gt%03d.pkl' "$WORK" "$I")

cd "$TRADIE_DIR"
python apply_policies.py --gt_path "$CHUNK_GT" --sample_path "$CHUNK" --pred_dir "$WORK/preds" --dataset waymo
