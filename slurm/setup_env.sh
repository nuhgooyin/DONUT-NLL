#!/bin/bash
# One-time environment setup on an Alliance LOGIN node (needs internet only for the wheelhouse on CVMFS).
#   bash -l slurm/setup_env.sh
# Uses the Alliance wheelhouse (--no-index) instead of uv/PyPI: compute nodes
# have no internet, and the pinned +cu124 wheels in pyproject.toml don't exist there.
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/donut}

module load StdEnv/2023 python/3.11 scipy-stack

virtualenv --no-download "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index torch torch_geometric torch_cluster pytorch_lightning tqdm protobuf

python -c "import torch, torch_geometric, torch_cluster, pytorch_lightning, google.protobuf; print('torch', torch.__version__, '| cuda build', torch.version.cuda)"
echo "Environment ready at $ENV_DIR"
