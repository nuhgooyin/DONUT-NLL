#!/bin/bash -l
#SBATCH --job-name=donut-smooth-v2-train
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

data_root=${1:?Usage: sbatch [options] slurm/smoothness_train.sh DATA_ROOT RUN_DIR [MAX_STEPS]}
run_dir=${2:?Pass a unique run directory shared by the array tasks}
max_steps=${3:-500}
case "${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}" in
    0) name=baseline; lambda_smooth=0 ;;
    1) name=smoothness; lambda_smooth=0.05 ;;
    2) name=smoothness-0.01; lambda_smooth=0.01 ;;
    3) name=smoothness-0.10; lambda_smooth=0.10 ;;
    *) echo 'Expected array task 0, 1, 2 or 3' >&2; exit 2 ;;
esac

[[ -d "$data_root/waymo/processed/train" && -d "$data_root/waymo/processed/val" ]] || {
    echo "Expected processed Waymo train and val directories under $data_root" >&2
    exit 2
}
[[ "$max_steps" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_STEPS must be positive' >&2; exit 2; }

if [[ ${LOAD_MODULES:-1} == 1 ]]; then
    module load StdEnv/2023 python/3.11 scipy-stack
fi
python_bin=${PYTHON_BIN:-$PWD/.venv/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

devices=${SLURM_NTASKS_PER_NODE:-${SLURM_NTASKS:-1}}
batch_size=${BATCH_SIZE:-2}
acc_batch_size=${ACC_BATCH_SIZE:-64}
seed=${SEED:-0}
workers=${NUM_WORKERS:-4}
checkpoint_interval=${CHECKPOINT_INTERVAL:-50}
checkpoint="$run_dir/ckpts/$name/last.ckpt"
start_args=(--no_resume)
if [[ ${RESUME:-0} == 1 ]]; then
    [[ -s "$checkpoint" ]] || { echo "Missing checkpoint to resume: $checkpoint" >&2; exit 2; }
    # The checkpoint is from this run. Older runs may have Path hyperparameters.
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    start_args=()
elif [[ -n ${INIT_CHECKPOINT:-} ]]; then
    [[ -s "$INIT_CHECKPOINT" ]] || { echo "Missing initialization checkpoint: $INIT_CHECKPOINT" >&2; exit 2; }
    start_args+=(--init_checkpoint "$INIT_CHECKPOINT")
fi
if [[ ${CHECKPOINT_SOCIAL:-1} == 1 ]]; then
    start_args+=(--checkpoint_social)
fi

echo "Commit: $(git rev-parse HEAD)"
echo "Training $name at lambda=$lambda_smooth for $max_steps optimizer steps with $devices GPU(s), seed $seed"
echo "Social attention activation checkpointing: ${CHECKPOINT_SOCIAL:-1}"
srun --kill-on-bad-exit=1 "$python_bin" -u train_donut_nll.py \
    --dataset waymo --data_root "$data_root" --name "$name" \
    --ckpt_root "$run_dir/ckpts" --log_root "$run_dir/csv_logs" \
    --batch_size "$batch_size" --acc_batch_size "$acc_batch_size" \
    --devices "$devices" --num_workers "$workers" --seed "$seed" \
    --max_steps "$max_steps" --tqdm_update 25 --lambda_smooth "$lambda_smooth" \
    --limit_val_batches 0 --log_every_n_steps 10 \
    --checkpoint_every_n_steps "$checkpoint_interval" "${start_args[@]}"

[[ -s "$checkpoint" ]] || { echo "Missing final checkpoint: $checkpoint" >&2; exit 1; }
echo "Final checkpoint: $checkpoint"
