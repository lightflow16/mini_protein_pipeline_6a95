#!/bin/bash
#
# One-time setup: create the SE3nv conda environment for RFdiffusion.
# Run on the HPC LOGIN node (NOT as sbatch) before your first RFdiffusion job.
#
#   chmod +x envs/001_hpc_setup_rfdiffusion_env.sh
#   bash envs/001_hpc_setup_rfdiffusion_env.sh
#
# After this, clone RFdiffusion and download model weights (see README.md Step 0).
# RFdiffusion repo: https://github.com/RosettaCommons/RFdiffusion
#
set -euo pipefail

ENV_NAME="${1:-SE3nv}"
RFD_DIR="${RFD_DIR:-$HOME/tools/RFDiffusion/rfdiffusion}"

# Load anaconda module (adjust module name for your cluster)
module load anaconda3/2024 2>/dev/null || module load anaconda3 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found. Load your Anaconda/Miniconda module first." >&2
  echo "  Try: module avail anaconda  OR  module avail miniconda" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Conda env '$ENV_NAME' already exists."
  echo "  To test: conda activate $ENV_NAME && python -c 'import hydra; print(hydra.__version__)'"
  echo "  To recreate: conda remove -n $ENV_NAME --all -y  then re-run this script."
  exit 0
fi

echo "Creating conda env: $ENV_NAME (Python 3.9, PyTorch 1.9, CUDA 11.1)"

if [ -f "$RFD_DIR/env/SE3nv.yml" ]; then
  echo "Creating from $RFD_DIR/env/SE3nv.yml"
  conda env create -f "$RFD_DIR/env/SE3nv.yml"
else
  echo "SE3nv.yml not found at $RFD_DIR/env/SE3nv.yml"
  echo "Creating minimal SE3nv env inline..."
  conda create -n "$ENV_NAME" python=3.9 -y
  conda activate "$ENV_NAME"
  conda install -n "$ENV_NAME" -c pytorch -c nvidia -c dglteam \
    pytorch=1.9 cudatoolkit=11.1 dgl-cuda11.1 -y 2>/dev/null || \
  conda install -n "$ENV_NAME" -c pytorch pytorch=1.9 -y
  conda activate "$ENV_NAME"
  pip install hydra-core pyrsistent
fi

conda activate "$ENV_NAME"

# Install RFdiffusion package (requires cloning the repo first)
if [ -f "$RFD_DIR/setup.py" ]; then
  echo "Installing RFdiffusion package from $RFD_DIR ..."
  pip install -e "$RFD_DIR" --no-deps 2>/dev/null || true
  if [ -f "$RFD_DIR/env/SE3Transformer/requirements.txt" ]; then
    pip install -r "$RFD_DIR/env/SE3Transformer/requirements.txt" --no-deps 2>/dev/null || true
  fi
else
  echo "WARN: $RFD_DIR/setup.py not found — clone RFdiffusion first (see README.md)."
fi

echo ""
echo "Done. Verify: conda activate $ENV_NAME && python -c 'import hydra; print(\"SE3nv OK\")'"
echo ""
echo "Next: download model weights:"
echo "  bash \$RFD_DIR/scripts/download_models.sh \$RFD_SCRATCH/models"
echo "  (RFD_SCRATCH = your scratch/output dir, e.g. \$HOME/rfd_scratch)"
