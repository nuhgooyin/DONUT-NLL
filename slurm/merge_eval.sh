#!/bin/bash -l
#SBATCH --job-name=donut-nll-merge-eval
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-02:00
#SBATCH --output=slurm_logs/%x-%j.out
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line:
# see CLUSTER_RUNBOOK.md section 2 for the SB_GPU / SB_CPU prefix of each cluster.
# Merge per-chunk TraDiE predictions and score each policy.
# Usage (from repo root): sbatch slurm/merge_eval.sh <work_dir>
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
TRADIE_DIR=${TRADIE_DIR:-$REPO_DIR/../TraDiE-policies}
WORK=$(realpath "$1")

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"

python "$REPO_DIR/slurm/tradie_chunks.py" merge "$WORK"

cd "$TRADIE_DIR"
for pred in "$WORK"/merged/*.pkl; do
    [ "$(basename "$pred")" = gt.pkl ] && continue
    echo "=== $(basename "$pred")"
    python eval_waymo.py --gt_path "$WORK/merged/gt.pkl" --pred_path "$pred"
done
