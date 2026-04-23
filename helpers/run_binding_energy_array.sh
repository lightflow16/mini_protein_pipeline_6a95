#!/bin/bash
#
# SLURM array worker: one item per task for PyRosetta binding energy.
#
# Usage:
#   sbatch --array=0-362%40 validation/run_binding_energy_array.sh \
#     $SOURCE_ROOT \
#     $ITEM_LIST \
#     $OUT_DIR
#
# If MANIFEST_TSV is set (report + rclone pipeline), each line is:
#   abs_path TAB expected_mpnn_sequence TAB mobile_chain TAB Design_ID_Hash TAB rclone_relpath
# Sequence is checked before InterfaceAnalyzerMover when expected is non-empty.
#
# Arguments (legacy mode when MANIFEST_TSV unset):
#   $1 -> root dir used for relative items (RoseTTAFold outputs or downloaded PDB root)
#   $2 -> newline-delimited item list file:
#         - design name (e.g., design_001), or
#         - relative pdb path (e.g., result/foo.pdb), or
#         - absolute pdb path
#   $3 -> output directory for per-task CSV + merged CSV
#
#SBATCH --job-name=pyrosetta_ddg
#SBATCH --output=pyrosetta_ddg_%A_%a.out
#SBATCH --error=pyrosetta_ddg_%A_%a.err
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00

set -euo pipefail

SOURCE_ROOT="${1:?Missing source root dir}"
ITEM_LIST="${2:?Missing item list file}"
OUT_DIR="${3:?Missing out dir}"
MODEL_FILE="${MODEL_FILE:-model_5.crderr.pdb}"
PYROSETTA_ENV="${PYROSETTA_ENV:-pyrosetta}"
PIPELINE_DIR="${PIPELINE_DIR:-$(pwd)}"

mkdir -p "$OUT_DIR"
export OUT_DIR="$OUT_DIR"
export MANIFEST_TSV="${MANIFEST_TSV:-}"

# Batch jobs often lack `module` until the site init script is sourced (login shells load it for free).
if ! type module >/dev/null 2>&1; then
  for _modinit in /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash /usr/share/Modules/init/bash; do
    if [[ -f "$_modinit" ]]; then
      # shellcheck disable=SC1090
      source "$_modinit"
      break
    fi
  done
fi

module load anaconda3/2024 2>/dev/null || module load anaconda3 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not on PATH after 'module load anaconda3'. Load your Anaconda module, then retry." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PYROSETTA_ENV" || {
  echo "ERROR: conda activate ${PYROSETTA_ENV} failed. Create env: validation/setup_pyrosetta_env.sh" >&2
  exit 1
}
# shellcheck disable=SC1091
source "$PIPELINE_DIR/helpers/resolve_pyrosetta_python.sh"
# PyRosetta/Rosetta + OpenBLAS/MKL can segfault on Slurm if thread pools fight CPU affinity (--cpu-bind).
# Default to single-threaded BLAS/OpenMP unless the user already exported overrides.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export GOTO_NUM_THREADS="${GOTO_NUM_THREADS:-1}"
# Reduce glibc arena contention + MKL/OpenMP quirks with Slurm cpu-bind (best-effort).
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"
export KMP_AFFINITY="${KMP_AFFINITY:-disabled}"
export MKL_DYNAMIC="${MKL_DYNAMIC:-FALSE}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"

if ! "$PYTHON_BIN" -c "import numpy as np; assert int(np.__version__.split('.')[0]) < 2, 'numpy>=2'; import pyrosetta" 2>/dev/null; then
  echo "ERROR: PyRosetta import failed, or NumPy is 2.x (many PyRosetta wheels SIGSEGV with numpy 2)." >&2
  echo "  python: $PYTHON_BIN" >&2
  "$PYTHON_BIN" -c "import numpy; print('numpy', numpy.__version__)" 2>/dev/null || true
  echo "  Fix:  $PYTHON_BIN -m pip install 'numpy>=1.26,<2' --upgrade" >&2
  exit 1
fi

# Manifest mode: expected MPNN sequence + chain per row (submit_binding_energy_from_report.sh)
if [ -n "${MANIFEST_TSV:-}" ] && [ -f "$MANIFEST_TSV" ]; then
  "$PYTHON_BIN" "$PIPELINE_DIR/helpers/run_pyrosetta_array_task.py"
  exit $?
fi

if [ ! -f "$ITEM_LIST" ]; then
  echo "ERROR: item list not found: $ITEM_LIST" >&2
  exit 1
fi

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
ITEM="$(sed -n "$((TASK_ID + 1))p" "$ITEM_LIST" || true)"

if [ -z "${ITEM:-}" ]; then
  echo "ERROR: No item mapped for array task id ${TASK_ID}" >&2
  exit 1
fi

# Resolve model path from item type.
MODEL_PATH=""
ITEM_KEY=""
if [ -f "$ITEM" ] && [[ "$ITEM" == *.pdb ]]; then
  MODEL_PATH="$ITEM"
  ITEM_KEY="$(basename "${ITEM%.pdb}")"
elif [[ "$ITEM" == *.pdb ]]; then
  MODEL_PATH="$SOURCE_ROOT/$ITEM"
  ITEM_KEY="$(basename "${ITEM%.pdb}")"
else
  ITEM_KEY="$ITEM"
  MODEL_PATH="$SOURCE_ROOT/$ITEM/model/$MODEL_FILE"
  if [ ! -f "$MODEL_PATH" ]; then
    MODEL_PATH="$SOURCE_ROOT/$ITEM/$MODEL_FILE"
  fi
fi

if [ ! -f "$MODEL_PATH" ]; then
  echo "ERROR: model not found for item '$ITEM' (looked at: $MODEL_PATH)" >&2
  exit 1
fi

SAFE_KEY="$(echo "$ITEM_KEY" | tr '/: ' '___')"
TMP_CSV="$OUT_DIR/${TASK_ID}__${SAFE_KEY}.csv"
PYROSETTA_INTERFACE="${PYROSETTA_INTERFACE:-A_B}"
FASTRELAX_ARGS=()
if [ "${FASTRELAX:-0}" = "1" ]; then
  FASTRELAX_ARGS=(--fastrelax)
fi
"$PYTHON_BIN" "$PIPELINE_DIR/helpers/compute_binding_energy.py" \
  "$MODEL_PATH" \
  --interface "$PYROSETTA_INTERFACE" \
  "${FASTRELAX_ARGS[@]}" \
  -o "$TMP_CSV"

echo "Wrote per-item energy: $TMP_CSV"
