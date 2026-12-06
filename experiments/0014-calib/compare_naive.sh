#!/bin/bash -l
#SBATCH --job-name=0014-cmpnaive
#SBATCH --cpus-per-task=2
#SBATCH --time=0-00:30
#SBATCH --output=slurm_logs/%x-%j.out
# Usage (from the experiment folder): sbatch ... compare_naive.sh <a.pkl> <b.pkl> [<a.pkl> <c.pkl> ...]
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack
source "${ENV_DIR:-$HOME/envs/donut}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
while [ $# -ge 2 ]; do echo "== $1 vs $2"; python experiments/0014-calib/compare_naive.py "$1" "$2"; shift 2; done
