#!/bin/bash -l
#SBATCH --job-name=det-sampling-timing
#SBATCH --cpus-per-task=6
#SBATCH --time=0-01:00
#SBATCH --output=slurm_logs/%x-%j.out
# Time sampling of the 286 smoke scenes on one GPU: normal, deterministic, deterministic again.
# Usage (from a code copy with smoke/data): sbatch ... det_timing.sh
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack
source "${ENV_DIR:-$HOME/envs/donut}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name --format=csv,noheader
S=experiments/det-sampling-2026-11-19
for run in normal det1 det2; do
    d=0; [ "$run" != normal ] && d=1
    t0=$(date +%s.%N)
    DETERMINISTIC=$d python $S/det_sample.py donut-nll --data_root smoke/data --save_dir det_test/$run --batch_size 4 2>&1 \
        | grep -E 'Saved|NONDETERMINISTIC|Error' || true
    echo "$run: $(echo "$(date +%s.%N) - $t0" | bc) s"
done
for pair in "det1 det2" "normal det1"; do set -- $pair
    echo "== $1 vs $2"; python experiments/0014-calib/compare_naive.py det_test/$1/donut-nll-val.pkl det_test/$2/donut-nll-val.pkl
done
