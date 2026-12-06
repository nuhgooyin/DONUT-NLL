#!/bin/bash -l
#SBATCH --job-name=donut-nll-eval
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-01:00
#SBATCH --output=slurm_logs/%x-%j.out
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line:
# see CLUSTER_RUNBOOK.md section 2 for the SB_GPU / SB_CPU prefix of each cluster.
# Apply TraDiE policies to a samples pickle and score every resulting prediction file.
# Usage (from repo root): sbatch slurm/eval_tradie.sh <samples.pkl> <gt.pkl> <pred_dir>
# Expects the TraDiE-policies repo next to this one (../TraDiE-policies).
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
TRADIE_DIR=${TRADIE_DIR:-$REPO_DIR/../TraDiE-policies}
SAMPLES=$(realpath "$1"); GT=$(realpath "$2"); PRED_DIR=$(realpath -m "$3")

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$TRADIE_DIR"

python apply_policies.py --gt_path "$GT" --sample_path "$SAMPLES" --pred_dir "$PRED_DIR" --dataset waymo
for pred in "$PRED_DIR"/*.pkl; do
    echo "=== $(basename "$pred")"
    python eval_waymo.py --gt_path "$GT" --pred_path "$pred"
done
