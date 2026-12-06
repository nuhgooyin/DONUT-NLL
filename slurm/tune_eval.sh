#!/bin/bash -l
#SBATCH --job-name=tune-eval
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=0-01:00
#SBATCH --output=slurm_logs/%x-%j.out
# Score several prediction pickles in parallel (one eval_waymo.py process per CPU).
#   sbatch slurm/tune_eval.sh work <work_dir> [<work_dir> ...]
#       merge each policies_array.sh work dir (slurm/tradie_chunks.py merge), then score every
#       merged/*.pkl except gt.pkl (and naive.pkl unless EVAL_NAIVE=1) against merged/gt.pkl.
#   sbatch slurm/tune_eval.sh pairs <gt.pkl> <pred.pkl> [<pred.pkl> ...]
# Each score goes to <pred>.metrics.txt and is printed at the end.
set -euo pipefail
ENV_DIR=${ENV_DIR:-$HOME/envs/donut}
REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
TRADIE_DIR=${TRADIE_DIR:-$REPO_DIR/../TraDiE-policies}
module load StdEnv/2023 python/3.11 scipy-stack
source "$ENV_DIR/bin/activate"

MODE=$1; shift
JOBS=$(mktemp)
if [ "$MODE" = work ]; then
    for w in "$@"; do
        w=$(realpath "$w")
        python "$REPO_DIR/slurm/tradie_chunks.py" merge "$w"
        for p in "$w"/merged/*.pkl; do
            b=$(basename "$p" .pkl)
            [ "$b" = gt ] && continue
            [ "$b" = naive ] && [ "${EVAL_NAIVE:-0}" != 1 ] && continue
            echo "$w/merged/gt.pkl $p" >> "$JOBS"
        done
    done
elif [ "$MODE" = pairs ]; then
    gt=$(realpath "$1"); shift
    for p in "$@"; do echo "$gt $(realpath "$p")" >> "$JOBS"; done
else
    sed -n '2,20p' "$0"; exit 1
fi

cd "$TRADIE_DIR"
xargs -P "${SLURM_CPUS_PER_TASK:-4}" -L 1 sh -c \
    'python eval_waymo.py --gt_path "$0" --pred_path "$1" > "$1.metrics.txt" 2>/dev/null || echo "FAILED $1"' < "$JOBS"
while read -r gt p; do
    echo "=== $p"; cat "$p.metrics.txt"
done < "$JOBS"
rm -f "$JOBS"
