#!/bin/bash
#
# PyRosetta binding energy — setup check + Slurm array submission.
#
# WHAT IT DOES:
#   1. Verifies the PyRosetta conda env exists and can import pyrosetta.
#   2. Finds all *.pdb files under PDBS_DIR.
#   3. Submits a Slurm array (one task per PDB) that runs compute_binding_energy.py.
#   4. Submits a merge job (after array) that concatenates per-PDB CSVs.
#
# USAGE (HPC, run from the github_pipeline directory):
#   cd /path/to/github_pipeline
#   sbatch 011_hpc_setup_and_submit_pyrosetta.sh
#
#   # Override input PDB folder:
#   export PDBS_DIR=/path/to/your/merged_pdbs
#   sbatch 011_hpc_setup_and_submit_pyrosetta.sh
#
# PREREQUISITES:
#   - envs/003_hpc_setup_pyrosetta_env.sh  (pyrosetta conda env, run once on login node)
#   - PDBS_DIR must contain *_merged_6a95_AB.pdb files (from step 008)
#
# OUTPUT:
#   validation/pyrosetta_YYYYMMDD_HHMMSS/binding_energies_merged.csv
#
#SBATCH --job-name=pyrosetta_setup
#SBATCH --output=pyrosetta_setup_%j.out
#SBATCH --error=pyrosetta_setup_%j.err
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

# ─── Resolve pipeline directory ───────────────────────────────────────────────
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/helpers/compute_binding_energy.py" ]; then
  PIPELINE_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
elif [ -f "$(pwd)/helpers/compute_binding_energy.py" ]; then
  PIPELINE_DIR="$(pwd)"
else
  PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
export PIPELINE_DIR

cd "$PIPELINE_DIR" || { echo "ERROR: cannot cd to PIPELINE_DIR=$PIPELINE_DIR" >&2; exit 1; }

# ─── Configuration ────────────────────────────────────────────────────────────
PYROSETTA_ENV="${PYROSETTA_ENV:-pyrosetta}"
PDBS_DIR="${PDBS_DIR:-$PIPELINE_DIR/pyrosetta_input_pdbs}"
PYROSETTA_INTERFACE="${PYROSETTA_INTERFACE:-A_B}"
FASTRELAX="${FASTRELAX:-0}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-40}"
SLURM_PARTITION="${SLURM_PARTITION:-small}"
SLURM_ARRAY_TIME="${SLURM_ARRAY_TIME:-01:00:00}"
SLURM_MERGE_TIME="${SLURM_MERGE_TIME:-00:30:00}"
SLURM_ARRAY_CPUS="${SLURM_ARRAY_CPUS:-2}"
SLURM_ARRAY_MEM="${SLURM_ARRAY_MEM:-8G}"
SLURM_MERGE_DEPENDENCY="${SLURM_MERGE_DEPENDENCY:-afterok}"

# ─── Load conda and activate PyRosetta env ────────────────────────────────────
module load anaconda3/2024 2>/dev/null || module load anaconda3 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not on PATH after module load." >&2
  echo "  Run: module avail anaconda" >&2; exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$PYROSETTA_ENV"; then
  echo "ERROR: conda env '$PYROSETTA_ENV' does not exist." >&2
  echo "  Create it first: bash $PIPELINE_DIR/envs/003_hpc_setup_pyrosetta_env.sh $PYROSETTA_ENV" >&2
  exit 1
fi
conda activate "$PYROSETTA_ENV"
# shellcheck disable=SC1091
source "$PIPELINE_DIR/helpers/resolve_pyrosetta_python.sh"

if ! "$PYTHON_BIN" -c "import pyrosetta" 2>/dev/null; then
  echo "ERROR: PyRosetta import failed in env '$PYROSETTA_ENV' (python: $PYTHON_BIN)" >&2
  echo "  Re-run: bash $PIPELINE_DIR/envs/003_hpc_setup_pyrosetta_env.sh $PYROSETTA_ENV" >&2
  exit 1
fi
echo "PyRosetta OK in env: $PYROSETTA_ENV  (python: $PYTHON_BIN)"

# ─── Find PDB files ────────────────────────────────────────────────────────────
if [ ! -d "$PDBS_DIR" ]; then
  echo "ERROR: PDB directory not found: $PDBS_DIR" >&2
  echo "  Set PDBS_DIR to the folder containing *_merged_6a95_AB.pdb files from step 008." >&2
  exit 1
fi

TS="$(date +%Y%m%d_%H%M%S)"
WORK_DIR="$PIPELINE_DIR/validation/pyrosetta_pdbs_$TS"
LIST_FILE="$WORK_DIR/pdb_paths.list"
MERGED_CSV="$WORK_DIR/binding_energies_merged.csv"
mkdir -p "$WORK_DIR"

python3 - "$PDBS_DIR" "$LIST_FILE" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])
pdbs = sorted(root.glob("*.pdb"))
out.write_text("\n".join(str(p.resolve()) for p in pdbs) + ("\n" if pdbs else ""))
print(f"Found {len(pdbs)} PDB files")
PY

N_PDBS="$(wc -l < "$LIST_FILE" | tr -d ' ')"
if [ "${N_PDBS:-0}" -eq 0 ]; then
  echo "ERROR: No .pdb files found in $PDBS_DIR" >&2; exit 1
fi
echo "Submitting PyRosetta array for $N_PDBS PDBs (concurrency $ARRAY_CONCURRENCY)..."

ARRAY_SPEC="0-$((N_PDBS - 1))%${ARRAY_CONCURRENCY}"

# ─── Submit array + merge ─────────────────────────────────────────────────────
ARRAY_JOB_ID="$(sbatch --parsable \
  -D "$PIPELINE_DIR" \
  --partition="$SLURM_PARTITION" \
  --time="$SLURM_ARRAY_TIME" \
  --nodes=1 --ntasks=1 \
  --cpus-per-task="$SLURM_ARRAY_CPUS" \
  --mem="$SLURM_ARRAY_MEM" \
  --array="$ARRAY_SPEC" \
  --export=ALL,MANIFEST_TSV=,PIPELINE_DIR="$PIPELINE_DIR",PYROSETTA_ENV="$PYROSETTA_ENV",PYROSETTA_INTERFACE="$PYROSETTA_INTERFACE",FASTRELAX="$FASTRELAX",OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1 \
  "$PIPELINE_DIR/helpers/run_binding_energy_array.sh" \
  "$PDBS_DIR" "$LIST_FILE" "$WORK_DIR")"

MERGE_JOB_ID="$(sbatch --parsable \
  -D "$PIPELINE_DIR" \
  --partition="$SLURM_PARTITION" \
  --time="$SLURM_MERGE_TIME" \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=2G \
  --dependency="${SLURM_MERGE_DEPENDENCY}:${ARRAY_JOB_ID}" \
  --job-name=merge_pyrosetta_ddg \
  --output="$WORK_DIR/merge_%j.out" \
  --error="$WORK_DIR/merge_%j.err" \
  --wrap="python3 '$PIPELINE_DIR/helpers/merge_binding_energy_csv.py' --input-dir '$WORK_DIR' -o '$MERGED_CSV'")"

echo ""
echo "======================================================="
echo " PyRosetta array submitted"
echo "  Array job:  $ARRAY_JOB_ID  (${N_PDBS} tasks, max ${ARRAY_CONCURRENCY} concurrent)"
echo "  Merge job:  $MERGE_JOB_ID  (runs after array)"
echo "  Work dir:   $WORK_DIR"
echo "  Output CSV: $MERGED_CSV"
echo "======================================================="
echo ""
echo "Monitor: squeue -u \$USER"
echo ""
echo "After merge completes, run:"
echo "  python 013_local_merge_binding_energy_csv.py  (if further merging needed)"
echo "  python 014_local_build_selection_summary.py   (final ranked table)"
