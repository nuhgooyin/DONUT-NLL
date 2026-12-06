#!/bin/bash -l
#SBATCH --job-name=donut-nll-sample
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-03:00                  # full val (44k scenes) takes ~1.5 h on one H100
#SBATCH --output=slurm_logs/%x-%j.out
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line:
# see CLUSTER_RUNBOOK.md section 2 for the SB_GPU / SB_CPU prefix of each cluster.
# Generate TraDiE samples from the newest checkpoint in ckpts/<model_name>/ on the val split.
# Usage (from repo root): sbatch slurm/sample.sh [model_name]   (default: donut-nll)
# Writes $SAVE_DIR/<model_name>-val.pkl.
# Overrides (env): DATA_ROOT (reads $DATA_ROOT/waymo/processed/val; default data),
#                  SAVE_DIR (default samples), BATCH_SIZE (default 4).
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
MODEL=${1:-donut-nll}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$REPO_DIR"

# Checkpoints we train store a pathlib.Path in their hyperparameters, which torch >= 2.6 refuses
# to unpickle by default (weights_only=True). These are our own checkpoints, so allow it.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

python sample_donut_nll.py "$MODEL" --data_root "${DATA_ROOT:-data}" --save_dir "${SAVE_DIR:-samples}" \
    --batch_size "${BATCH_SIZE:-4}"
