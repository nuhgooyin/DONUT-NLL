#!/bin/bash -l
#SBATCH --job-name=donut-nll-preprocess
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-02:00
#SBATCH --output=slurm_logs/%x-%j.out
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line:
# see CLUSTER_RUNBOOK.md section 2 for the SB_GPU / SB_CPU prefix of each cluster.
# Preprocess raw Waymo validation files and build the TraDiE ground-truth pickle.
# Usage (from repo root): sbatch slurm/preprocess_val.sh
# Overrides (env): RAW_DIR, PROCESSED_DIR, GT_PATH, TRADIE_DIR. Defaults are the full val split.
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
TRADIE_DIR=${TRADIE_DIR:-$REPO_DIR/../TraDiE-policies}
RAW_DIR=$(realpath "${RAW_DIR:-$REPO_DIR/data/waymo/raw/validation}")
PROCESSED_DIR=$(realpath -m "${PROCESSED_DIR:-$REPO_DIR/data/waymo/processed/val}")
GT_PATH=$(realpath -m "${GT_PATH:-$REPO_DIR/samples/gt_val.pkl}")

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"

echo "raw files: $(ls "$RAW_DIR" | grep -c 'tfrecord')"
cd "$REPO_DIR/preprocess"
python preprocess_waymo.py --splits val --raw_dir "$RAW_DIR" --processed_dir "$PROCESSED_DIR" \
    --num_workers "$SLURM_CPUS_PER_TASK"
echo "processed val scenes: $(ls "$PROCESSED_DIR" | wc -l)"

# prepare_waymo_gt.py imports tensorflow only to read TFRecords; slurm/tfshim provides that.
# Append to PYTHONPATH: the scipy-stack module puts numpy on it.
mkdir -p "$(dirname "$GT_PATH")"
cd "$TRADIE_DIR"
PYTHONPATH="$REPO_DIR/slurm/tfshim:$REPO_DIR/preprocess/waymo_protos:${PYTHONPATH:-}" \
    python prepare_waymo_gt.py --raw_dir "$RAW_DIR" --gt_path "$GT_PATH"
