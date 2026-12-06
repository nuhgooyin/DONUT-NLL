#!/bin/bash -l
#SBATCH --job-name=0009-subset
#SBATCH --time=0-02:00
#SBATCH --output=slurm_logs/%x-%j.out
# Build data_sub040: symlinks to the processed training scenes of raw shards 0-399 (194,613 scenes,
# the same subset 0008 trained on). Run from the experiment directory; Trillium needs CPU work to
# run as a 1-GPU job.
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack
source "${ENV_DIR:-$HOME/envs/donut}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
MAN=data_manifests/train_shards000-399.txt
mkdir -p data_manifests
[ -s "$MAN" ] || python slurm/make_subset.py manifest --raw_dir data/waymo/raw/training \
    --first 0 --last 399 --out "$MAN" --workers "${SLURM_CPUS_ON_NODE:-16}"
n=$(wc -l < "$MAN")
echo "manifest scenes: $n (expected 194613)"
[ "$n" -eq 194613 ] || { echo "error: manifest count differs from 0008's subset" >&2; exit 1; }
python slurm/make_subset.py link --manifest "$MAN" --src_root data --dst_root data_sub040
