#!/bin/bash -l
#SBATCH --job-name=donut-nll-1ep-ckptsoc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-02:00
#SBATCH --output=slurm_logs/%x-%j.out
# Sanity check for --checkpoint_social: 1 epoch on the processed training subset, 1 GPU.
# Like slurm/train_1ep.sh, plus the flag, a run name and BATCH_SIZE (env, default 4). Differences:
# - reads a frozen copy of the 990-scene training subset (DATA_SRC, default ckpt_social/data), since
#   data/waymo/processed/train is growing while the training download runs;
# - copies only processed/train to node-local disk and symlinks processed/val (57 GB, not copied);
# - validates on the first VAL_FRAC of the 44,097 val scenes (default 0.0227, about 1,000 scenes).
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line (CLUSTER_RUNBOOK.md §2).
# Usage (from repo root): $SB_GPU --export=ALL,BATCH_SIZE=4,RUN_NAME=... slurm/train_1ep_ckpt_social.sh
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
BATCH_SIZE=${BATCH_SIZE:-4}
RUN_NAME=${RUN_NAME:-ckpt-social-1ep-bs$BATCH_SIZE}
DATA_SRC=${DATA_SRC:-ckpt_social/data}
VAL_FRAC=${VAL_FRAC:-0.0227}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$REPO_DIR"

nvidia-smi
export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p "$SLURM_TMPDIR/data/waymo/processed"
cp -r "$DATA_SRC/waymo/processed/train" "$SLURM_TMPDIR/data/waymo/processed/"
ln -s "$(readlink -f "$DATA_SRC/waymo/processed/val")" "$SLURM_TMPDIR/data/waymo/processed/val"
echo "train scenes: $(ls "$SLURM_TMPDIR/data/waymo/processed/train" | wc -l)"

python train_donut_nll.py \
    --name "$RUN_NAME" \
    --dataset waymo \
    --data_root "$SLURM_TMPDIR/data" \
    --accelerator gpu \
    --devices 1 \
    --batch_size "$BATCH_SIZE" \
    --num_workers "$SLURM_CPUS_PER_TASK" \
    --max_epochs 1 \
    --limit_val_batches "$VAL_FRAC" \
    --tqdm_update 25 \
    --checkpoint_social
