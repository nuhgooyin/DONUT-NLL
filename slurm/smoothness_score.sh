#!/bin/bash -l
#SBATCH --job-name=donut-smooth-v2-score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

validation_dir=${1:?Usage: sbatch [options] slurm/smoothness_score.sh VALIDATION_DIR STEPS [scoring options]}
steps=${2:?Pass the expected optimizer step}
shift 2
if [[ ${LOAD_MODULES:-1} == 1 ]]; then
    module load StdEnv/2023 python/3.11 scipy-stack
fi
python_bin=${PYTHON_BIN:-$PWD/.venv/bin/python}

srun --kill-on-bad-exit=1 "$python_bin" -u compare_smoothness.py "$validation_dir" \
    --expected_steps "$steps" "$@"
