#!/bin/bash -l
#SBATCH --job-name=0012-memcheck
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-02:00
#SBATCH --output=slurm_logs/%x-%j.out
# Scene sizes of data_sub040 after the training transforms (slurm/scan_scenes.py, reused if the TSV
# exists), then peak memory of one fine-tune step per road-edge setting on the worst batches
# (mem_check.py). Usage (from the experiment folder): sbatch ... mem_check.sh
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack
source "${ENV_DIR:-$HOME/envs/donut}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -s scan_sub040.tsv ] || python slurm/scan_scenes.py --data_root data_sub040 --split train \
    --workers "$SLURM_CPUS_PER_TASK" --out scan_sub040.tsv
python experiments/0012-mapedges-ft/mem_check.py --scan scan_sub040.tsv --data_root data_sub040 --batches "${BATCHES:-worst}"
