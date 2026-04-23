# shellcheck shell=bash
# Source this file AFTER `conda activate "$PYROSETTA_ENV"`.
# Sets PYTHON_BIN to the env's interpreter (handles envs under CONDA_PREFIX,
# $CONDA_ROOT/envs/<name>, or $HOME/.conda/envs/<name>).
#
#   source "$PIPELINE_DIR/validation/resolve_pyrosetta_python.sh"

: "${PYROSETTA_ENV:?PYROSETTA_ENV must be set before sourcing resolve_pyrosetta_python.sh}"

hash -r 2>/dev/null || true
_CONDA_BASE="$(conda info --base)"
PYTHON_BIN=""

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  if [[ -x "${CONDA_PREFIX}/bin/python3" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python3"
  elif [[ -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
  fi
fi
if [[ -z "$PYTHON_BIN" && -x "${_CONDA_BASE}/envs/${PYROSETTA_ENV}/bin/python3" ]]; then
  PYTHON_BIN="${_CONDA_BASE}/envs/${PYROSETTA_ENV}/bin/python3"
fi
if [[ -z "$PYTHON_BIN" && -n "${HOME:-}" && -x "${HOME}/.conda/envs/${PYROSETTA_ENV}/bin/python3" ]]; then
  PYTHON_BIN="${HOME}/.conda/envs/${PYROSETTA_ENV}/bin/python3"
fi

if [[ -z "$PYTHON_BIN" ]]; then
  echo "ERROR: cannot find python3 for conda env '${PYROSETTA_ENV}'." >&2
  echo "  CONDA_PREFIX=${CONDA_PREFIX:-}" >&2
  echo "  Tried: \${CONDA_PREFIX}/bin/python3, ${_CONDA_BASE}/envs/${PYROSETTA_ENV}/bin/python3, \${HOME}/.conda/envs/${PYROSETTA_ENV}/bin/python3" >&2
  return 1 2>/dev/null || exit 1
fi

export PYTHON_BIN
