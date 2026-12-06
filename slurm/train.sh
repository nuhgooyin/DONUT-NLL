#!/bin/bash -l
#SBATCH --job-name=donut-nll-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4             # one task per GPU (Lightning's SLURM mode expects srun-launched ranks)
#SBATCH --time=1-00:00                  # Trillium and TamIA maximum; chain jobs for longer runs
#SBATCH --output=slurm_logs/%x-%j.out
# Train DONUT-NLL on one node with every GPU in the allocation (DDP, one srun task per GPU).
# All arguments are passed to train_donut_nll.py and override the defaults set below.
# Cluster-specific flags (--account, GPU request, --mem) go on the sbatch command line
# (CLUSTER_RUNBOOK.md section 2). Submit from the repo root, after `mkdir -p slurm_logs`:
#   Trillium: sbatch --account=def-ajbonner --gpus-per-node=4 slurm/train.sh --name <run> ...
#   TamIA:    sbatch --account=aip-ajbonner --gpus-per-node=h100:4 --mem=0 --cpus-per-task=12 slurm/train.sh --name <run> ...
# TamIA needs --cpus-per-task=12 (48 cores / 4 tasks): without it the job gets 1 core per task even
# though it holds the whole node. Trillium gives a 4-GPU job all 96 cores without asking.
# For a 1-GPU job add --ntasks-per-node=1 to sbatch (the task count must equal the GPU count).
# train_donut_nll.py resumes from the newest file in ckpts/<name>/, so resubmitting continues a run.
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}

module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$REPO_DIR"

nvidia-smi
NGPU=$(nvidia-smi -L | wc -l)
NTASKS=${SLURM_NTASKS_PER_NODE:-1}
if [ "$NGPU" != "$NTASKS" ]; then
    echo "error: $NGPU GPUs visible but --ntasks-per-node=$NTASKS; they must match" >&2
    exit 1
fi

# Split the node's cores evenly between the GPU processes. Each process keeps ~2 cores for itself
# (training loop, pin-memory thread) and gives the rest to its DataLoader workers.
NCPU=${SLURM_CPUS_ON_NODE:-$(nproc)}
CPT=$(( NCPU / NTASKS ))
WORKERS=$(( CPT - 2 )); (( WORKERS > 16 )) && WORKERS=16; (( WORKERS < 1 )) && WORKERS=1
(( CPT < 4 )) && echo "warning: only $CPT CPUs per GPU process; request more with sbatch --cpus-per-task" >&2
echo "node $(hostname): $NGPU GPUs, $NCPU CPUs -> $CPT CPUs and $WORKERS loader workers per GPU process"

export PYTORCH_ALLOC_CONF=expandable_segments:True
# $HOME is read-only on Trillium compute nodes; keep torch's kernel cache on scratch.
export PYTORCH_KERNEL_CACHE_PATH="$REPO_DIR/.cache/torch_kernels"
mkdir -p "$PYTORCH_KERNEL_CACHE_PATH"
# Auto-resume needs this: torch >= 2.6 loads checkpoints with weights_only=True by default, which
# rejects the pathlib.PosixPath (data_root) stored in our checkpoints' hyperparameters, so every
# resumed run crashed with UnpicklingError. Lightning passes weights_only=None, so this variable
# applies. Only for our own checkpoints in ckpts/<name>/; never resume from an untrusted file.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# DataLoader workers hand each HeteroData batch over as many shared-memory tensors, one file
# descriptor each; with ~10 workers per rank the default soft limit (1024) ran out ("Too many open
# files") and training hung. Raise the soft limit to the hard limit.
ulimit -n "$(ulimit -Hn)"
echo "open files limit: $(ulimit -n)"

srun --ntasks-per-node="$NTASKS" --cpus-per-task="$CPT" --kill-on-bad-exit=1 \
    python train_donut_nll.py \
        --dataset waymo \
        --accelerator gpu \
        --devices "$NGPU" \
        --num_workers "$WORKERS" \
        --tqdm_update 50 \
        "$@"
