#!/bin/bash
#
# RF Diffusion — backbone scaffold generation for 6A95 (NavPaS + DC1A toxin).
#
# WHAT IT DOES:
#   Runs RFdiffusion to generate new protein backbone scaffolds that mimic the
#   DC1A toxin (chain B of 6A95) binding pose while allowing sequence redesign.
#
# USAGE (HPC, single job):
#   sbatch 002_hpc_run_rfdiffusion_6a95.sh /path/to/6A95_no_glycan.pdb
#
# PREREQUISITES:
#   - envs/001_hpc_setup_rfdiffusion_env.sh  (SE3nv conda env)
#   - RFdiffusion cloned + model weights downloaded (see README.md)
#   - Source configs/pipeline_6a95.env first, or export variables below
#
#SBATCH --job-name=rfd_6a95
#SBATCH --output=rfd_6a95_%j.out
#SBATCH --error=rfd_6a95_%j.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail

# ─── Load config ──────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/configs/pipeline_6a95.env" ]; then
  set -a; source "$SCRIPT_DIR/configs/pipeline_6a95.env"; set +a
fi

# ─── Required paths — set in configs/pipeline_6a95.env or export before running ──
RFD_DIR="${RFD_DIR:?ERROR: Set RFD_DIR to your RFdiffusion install (e.g. \$HOME/tools/RFDiffusion/rfdiffusion)}"
RFD_SCRATCH="${RFD_SCRATCH:?ERROR: Set RFD_SCRATCH to your scratch/output directory}"
RF_CONDA_ENV="${RF_CONDA_ENV:-SE3nv}"

# Input PDB: first argument, or RFD_INPUT_PDB env var, or INPUT_6A95
if [ -n "${1:-}" ]; then
  INPUT_PDB="$1"
else
  INPUT_PDB="${RFD_INPUT_PDB:-${INPUT_6A95:-}}"
fi
if [ -z "$INPUT_PDB" ] || [ ! -f "$INPUT_PDB" ]; then
  echo "ERROR: Provide 6A95 PDB path as argument or set INPUT_6A95/RFD_INPUT_PDB" >&2
  echo "  Usage: sbatch 002_hpc_run_rfdiffusion_6a95.sh /path/to/6A95_no_glycan.pdb" >&2
  echo "  (Run 001_local_strip_glycans.py first to remove glycans from 6A95.pdb)" >&2
  exit 1
fi

RUN_ID="${RUN_ID:-6a95_$(date +%Y%m%d_%H%M)}"
OUTPUT_PREFIX="${RFD_SCRATCH}/my_beta_designs/${RUN_ID}/${RUN_ID}"

# 6A95 config: B1-57 (toxin, kept) + 50-70 (design new binder) + A47-999 (channel, fixed context)
CONTIGS="${RFD_CONTIGS:-[B1-57/0 50-70/0 A47-999/0]}"
HOTSPOTS="${RFD_HOTSPOTS:-[B41,B21,B44,B55,B16,B56]}"
CKPT="${RFD_CKPT:-$RFD_SCRATCH/models/Complex_beta_ckpt.pt}"
NUM_DESIGNS="${RFD_NUM_DESIGNS:-100}"

# ─── Activate RFdiffusion environment ────────────────────────────────────────
module load anaconda3/2024 2>/dev/null || true
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate "$RF_CONDA_ENV"

# ─── Validate ─────────────────────────────────────────────────────────────────
if [ ! -f "$RFD_DIR/scripts/run_inference.py" ]; then
  echo "ERROR: run_inference.py not found under RFD_DIR=$RFD_DIR" >&2
  echo "  Clone RFdiffusion: git clone https://github.com/RosettaCommons/RFdiffusion $RFD_DIR" >&2
  exit 1
fi
if [ ! -f "$CKPT" ]; then
  echo "ERROR: RFdiffusion checkpoint not found: $CKPT" >&2
  echo "  Download weights: bash $RFD_DIR/scripts/download_models.sh \$(dirname $CKPT)" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT_PREFIX")"

echo "======================================================="
echo " RFdiffusion — 6A95 scaffold generation"
echo " RUN_ID:     $RUN_ID"
echo " Input PDB:  $INPUT_PDB"
echo " Output:     $OUTPUT_PREFIX"
echo " Num designs: $NUM_DESIGNS"
echo " Contigs:    $CONTIGS"
echo " Hotspots:   $HOTSPOTS"
echo "======================================================="

cd "$RFD_DIR"

srun python ./scripts/run_inference.py \
  "inference.input_pdb=$INPUT_PDB" \
  "contigmap.contigs=$CONTIGS" \
  "ppi.hotspot_res=$HOTSPOTS" \
  "inference.ckpt_override_path=$CKPT" \
  "inference.output_prefix=$OUTPUT_PREFIX" \
  "inference.num_designs=$NUM_DESIGNS"

echo ""
echo "RF Diffusion complete."
echo "  PDB scaffolds in: $(dirname "$OUTPUT_PREFIX")"
echo ""
echo "Next step: 003_hpc_run_solublempnn_6a95_cysfixed.sh"
echo "  Pass the scaffold PDBs from: $(dirname "$OUTPUT_PREFIX")"
