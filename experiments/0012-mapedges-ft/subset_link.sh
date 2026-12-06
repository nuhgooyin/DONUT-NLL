#!/bin/bash -l
#SBATCH --job-name=0012-subset
#SBATCH --time=0-00:30
#SBATCH --output=slurm_logs/%x-%j.out
# Build data_sub040 in this experiment folder: symlinks to the processed scenes of raw shards 0-399
# (194,613 scenes, 0008-0011's subset) inside SRC_ROOT, plus a link to its val split. Only reads
# SRC_ROOT. make_subset.py checks counts, broken links and missing IDs, and fails on any problem.
# Usage (from the experiment folder): sbatch ... --export=ALL,SRC_ROOT=<data root> subset_link.sh
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack
source "${ENV_DIR:-$HOME/envs/donut}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
python slurm/make_subset.py link --manifest data_manifests/train_shards000-399.txt \
    --src_root "$SRC_ROOT" --dst_root data_sub040
