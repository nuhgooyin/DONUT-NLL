#!/bin/bash -l
#SBATCH --job-name=donut-nll-ckptsoc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-01:00
#SBATCH --output=slurm_logs/%x-%j.out
# Runs one python script for the --checkpoint_social experiment (activation checkpointing in
# SocialAttention): the equivalence test, bench_memory.py or profile_memory.py.
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line (CLUSTER_RUNBOOK.md §2).
# Usage (from repo root): $SB_GPU slurm/ckpt_social_job.sh slurm/bench_memory.py --checkpoint_social ...
# Use __JOBID__ in arguments for the Slurm job id, e.g. --out bench/x-__JOBID__.json.
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$REPO_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv
args=()
for a in "$@"; do args+=("${a//__JOBID__/$SLURM_JOB_ID}"); done
python "${args[@]}"
