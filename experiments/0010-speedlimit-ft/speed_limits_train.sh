#!/bin/bash -l
#SBATCH --job-name=0010-speedlimits
#SBATCH --time=0-01:00
#SBATCH --output=slurm_logs/%x-%j.out
# Extract per-lane speed limits for raw training shards 0-399 (the 40% subset of 0008-0011) into
# speed_limits/train.pkl, then check its scenes are exactly data_manifests/train_shards000-399.txt
# (194,613 scenes). Run from the experiment directory; on Trillium CPU work runs as a 1-GPU job.
set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack
source "${ENV_DIR:-$HOME/envs/donut}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
python slurm/speed_limits.py --raw_dir data/waymo/raw/training --first 0 --last 399 \
    --out speed_limits/train.pkl --workers "${SLURM_CPUS_ON_NODE:-16}"
python - <<'EOF'
import pickle
table = pickle.load(open('speed_limits/train.pkl', 'rb'))
manifest = [l.strip() for l in open('data_manifests/train_shards000-399.txt') if l.strip()]
same = set(table) == set(manifest)
print(f'speed-limit scenes: {len(table)}; manifest scenes: {len(manifest)}; identical sets: {same}')
if not same or len(table) != 194613:
    raise SystemExit('error: speed-limit scenes differ from the 0-399 manifest')
EOF
