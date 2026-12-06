#!/bin/bash -l
#SBATCH --job-name=0014-records
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-03:00
#SBATCH --output=slurm_logs/%x-%j.out
# Forward passes of the released model over all validation scenes; stores calibration records
# (calib_records.py). Usage (from the experiment folder): sbatch ... records.sh <out.npz> [extra args]
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack
source "${ENV_DIR:-$HOME/envs/donut}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python experiments/0014-calib/calib_records.py --data_root data --batch_size 4 --out "$@"
