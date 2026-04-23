#!/bin/bash
#
# One-time setup: create the mlfold conda environment for ProteinMPNN / SolubleMPNN.
# Run on the HPC LOGIN node (NOT as sbatch) before your first MPNN job.
#
#   chmod +x envs/002_hpc_setup_mpnn_env.sh
#   bash envs/002_hpc_setup_mpnn_env.sh
#
# ProteinMPNN repo: https://github.com/dauparas/ProteinMPNN
# SolubleMPNN repo: https://github.com/dauparas/LigandMPNN  (soluble_model_weights branch)
#   OR: download soluble_model_weights from:
#   https://github.com/dauparas/ProteinMPNN/tree/main/soluble_model_weights
#
set -euo pipefail

ENV_NAME="${1:-mlfold}"

module load anaconda3/2024 2>/dev/null || module load anaconda3 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found. Load your Anaconda/Miniconda module first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Conda env '$ENV_NAME' already exists."
  echo "  To test: conda activate $ENV_NAME && python -c 'import torch; print(torch.__version__)'"
  echo "  To recreate: conda remove -n $ENV_NAME --all -y  then re-run this script."
  exit 0
fi

echo "Creating conda env: $ENV_NAME (Python 3.9, PyTorch 1.12+, CUDA 11)"
conda create -n "$ENV_NAME" python=3.9 -y
conda activate "$ENV_NAME"

# PyTorch with CUDA (adjust cuda version for your cluster; 11.3 and 11.7 also common)
conda install -n "$ENV_NAME" -c pytorch -c nvidia \
  pytorch torchvision cudatoolkit=11.3 -y 2>/dev/null || \
conda install -n "$ENV_NAME" -c pytorch pytorch -y

conda activate "$ENV_NAME"
pip install numpy scipy

echo ""
echo "Done. Verify: conda activate $ENV_NAME && python -c 'import torch; print(\"mlfold OK, torch\", torch.__version__)'"
echo ""
echo "Next: clone ProteinMPNN and add soluble_model_weights:"
echo "  git clone https://github.com/dauparas/ProteinMPNN \$HOME/tools/ProteinMPNN"
echo "  # Download soluble_model_weights (e.g. v_48_020.pt or soluble_mpnn.pt)"
echo "  # into \$HOME/tools/ProteinMPNN/soluble_model_weights/"
echo "  # See: https://github.com/dauparas/ProteinMPNN#solublempnn"
