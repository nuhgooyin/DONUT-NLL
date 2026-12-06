#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --output=slurm_logs/%x-%j.out
# H2: target position-NLL records (0014's calib_records.py) for one checkpoint on the first 5,000 validation
# scenes, deterministic GPU kernels, --road_max_degree 100. Env: CKPT, OUT. Usage: sbatch ... h2_records.sh
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack
source "${ENV_DIR:-$HOME/envs/donut}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python - "$CKPT" "$OUT" <<'PY'
import runpy, sys, torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark = False
ckpt, out = sys.argv[1], sys.argv[2]
sys.argv = ['calib_records.py', '--data_root', 'data', '--ckpt', ckpt, '--out', out, '--limit', '5000',
            '--road_max_degree', '100', '--batch_size', '4']
runpy.run_path('experiments/0014-calib/calib_records.py', run_name='__main__')
PY
