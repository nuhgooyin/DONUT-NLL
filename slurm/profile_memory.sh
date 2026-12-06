#!/bin/bash -l
#SBATCH --job-name=donut-nll-profile
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-00:40
#SBATCH --output=slurm_logs/%x-%j.out
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line:
# see CLUSTER_RUNBOOK.md section 2 for the SB_GPU / SB_CPU prefix of each cluster.
# Where GPU memory goes in agent-heavy scenes (slurm/profile_memory.py).
# Usage (from repo root): $SB_GPU slurm/profile_memory.sh
# Reads data/waymo/processed/train; writes bench/profile_memory-<jobid>.{json,txt}.
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$REPO_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv
python slurm/profile_memory.py --data_root data --split train --out "bench/profile_memory-$SLURM_JOB_ID.json"
