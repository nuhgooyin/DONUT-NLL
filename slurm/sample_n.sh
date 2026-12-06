#!/bin/bash -l
#SBATCH --job-name=tune-sample-n
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-04:00
#SBATCH --output=slurm_logs/%x-%j.out
# Like slurm/sample.sh, with a configurable number of samples per agent.
# Usage (from repo root): sbatch slurm/sample_n.sh [model_name]
# Env: NUM_SAMPLES (default 3000), DATA_ROOT (reads $DATA_ROOT/waymo/processed/val; default data),
#      SAVE_DIR (default samples), BATCH_SIZE (default 4). Writes $SAVE_DIR/<model_name>-val.pkl.
set -euo pipefail
ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
MODEL=${1:-donut-nll}
module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$REPO_DIR"
python sample_donut_nll.py "$MODEL" --data_root "${DATA_ROOT:-data}" --save_dir "${SAVE_DIR:-samples}" \
    --batch_size "${BATCH_SIZE:-4}" --num_samples "${NUM_SAMPLES:-3000}"
