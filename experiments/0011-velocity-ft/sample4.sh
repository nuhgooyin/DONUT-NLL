#!/bin/bash -l
#SBATCH --job-name=0011-eval-sample
#SBATCH --nodes=1
#SBATCH --time=0-03:00                  # full val takes ~1.5 h per model on one H100
#SBATCH --output=slurm_logs/%x-%j.out
# TamIA allocates whole 4-GPU nodes: sample up to 4 models at once, one per GPU, with the same
# command as slurm/sample.sh. Writes $SAVE_DIR/<model>-val.pkl; per-model logs in $SAVE_DIR/logs/.
# Usage (from the repo root): sbatch <TamIA whole-node prefix> sample4.sh <model> [<model> ...]
set -euo pipefail
ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
SAVE_DIR=${SAVE_DIR:-samples/eval}
module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"
cd "$SLURM_SUBMIT_DIR"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # our own checkpoints store a Path (see slurm/sample.sh)
mkdir -p "$SAVE_DIR/logs"
nvidia-smi -L
(( $# <= 4 )) || { echo "error: at most 4 models per node" >&2; exit 1; }

pids=(); gpu=0
for model in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpu python sample_donut_nll.py "$model" --data_root "${DATA_ROOT:-data}" \
        --save_dir "$SAVE_DIR" --batch_size "${BATCH_SIZE:-4}" > "$SAVE_DIR/logs/$model-sample.log" 2>&1 &
    pids+=($!); echo "$model on GPU $gpu (pid $!)"; gpu=$((gpu + 1))
done
fail=0
for i in "${!pids[@]}"; do
    model=${@:$((i + 1)):1}
    if wait "${pids[$i]}"; then echo "$model: $(grep -h 'Saved' "$SAVE_DIR/logs/$model-sample.log")"
    else echo "$model: FAILED (see $SAVE_DIR/logs/$model-sample.log)"; fail=1; fi
done
exit $fail
