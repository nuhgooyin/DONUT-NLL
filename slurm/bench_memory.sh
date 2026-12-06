#!/bin/bash -l
#SBATCH --job-name=donut-nll-bench
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-01:00
#SBATCH --output=slurm_logs/%x-%j.out
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line:
# see CLUSTER_RUNBOOK.md section 2 for the SB_GPU / SB_CPU prefix of each cluster.
# Peak GPU memory and training speed for batch sizes 2/4/8 in fp32 and bf16 (slurm/bench_memory.py).
# Usage (from repo root): $SB_GPU slurm/bench_memory.sh
# Reads data/waymo/processed/train; writes bench/bench_memory-<jobid>.json.
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$REPO_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv
python slurm/bench_memory.py --data_root data --split train --batch_sizes 2 4 8 \
    --precisions fp32 bf16 --steps 30 --out "bench/bench_memory-$SLURM_JOB_ID.json"
