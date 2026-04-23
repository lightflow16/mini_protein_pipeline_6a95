#!/bin/bash
#
# One-time setup: create a conda env with PyRosetta (academic / pyrosetta_installer).
# Run on the HPC LOGIN node (interactive), NOT as sbatch, before your first PyRosetta job.
#
#   chmod +x envs/003_hpc_setup_pyrosetta_env.sh
#   bash envs/003_hpc_setup_pyrosetta_env.sh
#   # or:  bash envs/003_hpc_setup_pyrosetta_env.sh my_env_name
#
# Requires: network access for pip + wheel download; PyRosetta license/terms per RosettaCommons.
#
set -euo pipefail

ENV_NAME="${1:-pyrosetta}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && cd .. && pwd)"

module load anaconda3/2024 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found. module load anaconda3/2024 (or your site module)." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Conda env '$ENV_NAME' already exists."
  echo "Activate and test:  conda activate $ENV_NAME && python -c \"import pyrosetta; pyrosetta.init('-mute all'); print('ok')\""
  echo "If jobs segfault after import, pin NumPy 1.x:  conda activate $ENV_NAME && python -m pip install 'numpy>=1.26,<2' --upgrade"
  echo "To recreate from scratch:  conda remove -n $ENV_NAME --all -y  then re-run this script."
  exit 0
fi

echo "Creating conda env: $ENV_NAME (python 3.11)"
conda create -n "$ENV_NAME" python=3.11 -y
conda activate "$ENV_NAME"
export PYROSETTA_ENV="$ENV_NAME"
# shellcheck disable=SC1091
  source "$SCRIPT_DIR/helpers/resolve_pyrosetta_python.sh"

echo "Installing PyRosetta via pyrosetta-installer (download may take several minutes)..."
"$PYTHON_BIN" -m pip install -U pip wheel
"$PYTHON_BIN" -m pip install pyrosetta-installer
"$PYTHON_BIN" - <<'PY'
import pyrosetta_installer
pyrosetta_installer.install_pyrosetta()
PY

# PyRosetta pip wheels are built against NumPy 1.x; NumPy 2.x often causes native SIGSEGV at runtime.
echo "Pinning NumPy 1.x (required for stable PyRosetta on many Linux clusters)..."
"$PYTHON_BIN" -m pip install "numpy>=1.26,<2" --upgrade

echo "Verifying import..."
"$PYTHON_BIN" -c "import pyrosetta; pyrosetta.init('-mute all'); print('PyRosetta OK')"

echo ""
echo "Done. Use this env in jobs:  export PYROSETTA_ENV=$ENV_NAME"
echo "Or:  conda activate $ENV_NAME"
