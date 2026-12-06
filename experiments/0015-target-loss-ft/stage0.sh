#!/bin/bash -l
#SBATCH --job-name=0015-stage0
#SBATCH --nodes=1
#SBATCH --output=slurm_logs/%x-%j.out
# Stage 0 on one GPU: (1) fast cap-100 edges identical to 0013's on 286 validation scenes and on the 16 most
# crowded training scenes (torch_cluster on GPU); (2) training-step time for released edges, 0013's cap-100
# code (ref_code/) and the fast cap-100 code. Usage (from the experiment folder): sbatch ... stage0.sh
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack
source "${ENV_DIR:-$HOME/envs/donut}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name --format=csv,noheader
export PYTORCH_ALLOC_CONF=expandable_segments:True
S=experiments/0015-target-loss-ft
echo "== exactness, 286 validation scenes, batch 4"
python $S/check_edges_fast.py . ref_code data_sub040/waymo/processed/val 286 4 --device cuda
echo "== exactness, 16 most crowded training scenes, batch 8"
python $S/check_edges_fast.py . ref_code crowded16.txt 16 8 --device cuda
echo "== training-step time, 1 GPU, batch 8"
python $S/bench_edges.py . data_sub040 "released edges" --steps 40
python $S/bench_edges.py ref_code data_sub040 "cap 100, 0013 code" --road_max_degree 100 --steps 40
python $S/bench_edges.py . data_sub040 "cap 100, fast code" --road_max_degree 100 --steps 40
