#!/bin/bash -l
#SBATCH --job-name=donut-nll-1ep
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-02:00                  # 1 epoch on the small subset; raise for real runs
#SBATCH --output=slurm_logs/%x-%j.out
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line:
# see CLUSTER_RUNBOOK.md section 2 for the SB_GPU / SB_CPU prefix of each cluster.
# Submit from the repo root:  mkdir -p slurm_logs && sbatch slurm/train_1ep.sh
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$REPO_DIR"

nvidia-smi
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Copy preprocessed data to node-local disk for fast reads (layout: <root>/waymo/processed/{train,val}).
mkdir -p "$SLURM_TMPDIR/data"
cp -r data/waymo "$SLURM_TMPDIR/data/"

# ckpts/ and csv_logs/ stay in the repo dir so they survive the job.
# The script auto-resumes from the newest checkpoint in ckpts/<name>/, so resubmitting continues training.
python train_donut_nll.py \
    --name donut-nll-cc-1ep \
    --dataset waymo \
    --data_root "$SLURM_TMPDIR/data" \
    --accelerator gpu \
    --devices 1 \
    --batch_size 2 \
    --num_workers "$SLURM_CPUS_PER_TASK" \
    --max_epochs 1 \
    --tqdm_update 25
