#!/bin/bash -l
#SBATCH --job-name=tune-split
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --time=0-01:00
#SBATCH --output=slurm_logs/%x-%j.out
# Split scenario-keyed pickles into the tune/report/screen parts (slurm/split_val.py).
# Usage (from repo root): sbatch slurm/tune_split.sh <out_dir> <in.pkl> [<in.pkl> ...]
# Writes <out_dir>/<stem>-<part>.pkl. Env: PARTS (default "tune report screen").
set -euo pipefail
ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
OUT=$1; shift
for f in "$@"; do
    python "$REPO_DIR/slurm/split_val.py" split "$f" "$OUT/$(basename "$f" .pkl)" ${PARTS:-tune report screen}
done
