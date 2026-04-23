#!/bin/bash
#
# SolubleMPNN — sequence design on 6A95 chain B (DC1A toxin) with fixed cysteines.
#
# WHAT IT DOES:
#   Runs SolubleMPNN (soluble_model_weights) to design sequences for chain B of 6A95.
#   Chain A (NavPaS receptor) is fixed context. Eight native cysteines forming the
#   cystine-knot disulfide scaffold are locked (not redesigned).
#   Generates ~10,000 sequences per input PDB across temperatures 0.3, 0.4, 0.5.
#
# USAGE:
#   Single PDB:
#     sbatch 003_hpc_run_solublempnn_6a95_cysfixed.sh /path/to/scaffold.pdb
#
#   Slurm array (one PDB per task):
#     export INPUT_PDB_LIST=/path/to/one_pdb_per_line.txt
#     sbatch --array=0-$((N-1)) 003_hpc_run_solublempnn_6a95_cysfixed.sh
#
#   Interactive (local, no Slurm):
#     conda activate mlfold
#     bash 003_hpc_run_solublempnn_6a95_cysfixed.sh /path/to/scaffold.pdb
#
# PREREQUISITES:
#   - envs/002_hpc_setup_mpnn_env.sh  (mlfold conda env)
#   - ProteinMPNN/SolubleMPNN cloned at MPNN_DIR with soluble_model_weights/
#   - helpers/ folder must be in the same directory as this script
#   - Source configs/pipeline_6a95.env first, or export the variables below
#
#SBATCH --job-name=mpnn_6a95_sol
#SBATCH --output=mpnn_6a95_sol_%A_%a.out
#SBATCH --error=mpnn_6a95_sol_%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-0

set -euo pipefail

# Portable absolute path (readlink -f not on macOS)
abspath() { python3 -c "import os,sys; print(os.path.realpath(sys.argv[1]))" "$1"; }

# ─── Resolve pipeline root ────────────────────────────────────────────────────
# Under sbatch, Slurm copies the script to /var/spool/slurm/...; use SLURM_SUBMIT_DIR.
if [ -n "${PIPELINE_ROOT_OVERRIDE:-}" ] && [ -f "${PIPELINE_ROOT_OVERRIDE}/helpers/pipeline_data.py" ]; then
  PIPELINE_ROOT="$(cd "${PIPELINE_ROOT_OVERRIDE}" && pwd)"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/helpers/pipeline_data.py" ]; then
  PIPELINE_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
elif [ -f "$(pwd)/helpers/pipeline_data.py" ]; then
  PIPELINE_ROOT="$(pwd)"
else
  PIPELINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
export PIPELINE_ROOT

cd "$PIPELINE_ROOT" || { echo "ERROR: cannot cd to PIPELINE_ROOT=$PIPELINE_ROOT" >&2; exit 1; }

# ─── Load config ──────────────────────────────────────────────────────────────
if [ -f "$PIPELINE_ROOT/configs/pipeline_6a95.env" ]; then
  set -a; source "$PIPELINE_ROOT/configs/pipeline_6a95.env"; set +a
fi

# ─── Required paths ───────────────────────────────────────────────────────────
MPNN_DIR="${MPNN_DIR:?ERROR: Set MPNN_DIR to your ProteinMPNN install (e.g. \$HOME/tools/ProteinMPNN)}"
RFD_SCRATCH="${RFD_SCRATCH:?ERROR: Set RFD_SCRATCH to your scratch/output directory}"
MPNN_CONDA_ENV="${MPNN_CONDA_ENV:-mlfold}"

# SolubleMPNN repo root — same as MPNN_DIR if soluble_model_weights/ is there
SOLUBLE_MPNN_DIR="${SOLUBLE_MPNN_DIR:-$MPNN_DIR}"
PATH_TO_MODEL_WEIGHTS="${PATH_TO_MODEL_WEIGHTS:-$SOLUBLE_MPNN_DIR/soluble_model_weights}"
PATH_TO_MODEL_WEIGHTS="$(abspath "$PATH_TO_MODEL_WEIGHTS")"

# Verify not pointing at vanilla weights
case "$PATH_TO_MODEL_WEIGHTS" in
  */vanilla_model_weights|*/vanilla_model_weights/)
    echo "ERROR: PATH_TO_MODEL_WEIGHTS must point at soluble_model_weights, not vanilla." >&2; exit 1 ;;
esac
if [ ! -d "$PATH_TO_MODEL_WEIGHTS" ]; then
  echo "ERROR: Soluble model weights not found: $PATH_TO_MODEL_WEIGHTS" >&2
  echo "  Download: https://github.com/dauparas/ProteinMPNN#solublempnn" >&2
  exit 1
fi
case "$PATH_TO_MODEL_WEIGHTS" in */) ;; *) PATH_TO_MODEL_WEIGHTS="${PATH_TO_MODEL_WEIGHTS}/" ;; esac

# Auto-detect checkpoint name
SOLUBLE_MODEL_NAME="${SOLUBLE_MODEL_NAME:-}"
if [ -z "$SOLUBLE_MODEL_NAME" ]; then
  for cand in soluble_mpnn v_48_020; do
    if [ -f "${PATH_TO_MODEL_WEIGHTS}${cand}.pt" ]; then SOLUBLE_MODEL_NAME="$cand"; break; fi
  done
fi
if [ -z "$SOLUBLE_MODEL_NAME" ] || [ ! -f "${PATH_TO_MODEL_WEIGHTS}${SOLUBLE_MODEL_NAME}.pt" ]; then
  echo "ERROR: No .pt checkpoint in $PATH_TO_MODEL_WEIGHTS (tried soluble_mpnn, v_48_020)" >&2
  exit 1
fi

# ─── Input PDB resolution ─────────────────────────────────────────────────────
if [ -n "${1:-}" ]; then
  INPUT_PDB="$1"
elif [ -n "${INPUT_PDB_LIST:-}" ] && [ -f "$INPUT_PDB_LIST" ]; then
  _tid="${SLURM_ARRAY_TASK_ID:-0}"
  INPUT_PDB="$(sed -n "$((_tid + 1))p" "$INPUT_PDB_LIST" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
  echo "[array] task=$_tid -> $INPUT_PDB"
else
  INPUT_PDB="${INPUT_PDB:-}"
fi
if [ -z "$INPUT_PDB" ] || [ ! -f "$INPUT_PDB" ]; then
  echo "ERROR: Provide scaffold PDB as argument, or set INPUT_PDB / INPUT_PDB_LIST" >&2
  echo "  Usage: sbatch $0 /path/to/scaffold.pdb" >&2
  exit 1
fi

# ─── Run ID and output paths ──────────────────────────────────────────────────
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  RUN_ID="${RUN_ID:-6a95_toxin_soluble_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-run}}_${SLURM_ARRAY_TASK_ID}}"
else
  RUN_ID="${RUN_ID:-6a95_toxin_soluble_$(date +%Y%m%d_%H%M%S)}"
fi

RUN_OUTPUT_DIR="${RUN_OUTPUT_DIR:-$RFD_SCRATCH/my_beta_designs/${RUN_ID}}"
mkdir -p "$RUN_OUTPUT_DIR/inputs"

DESIGN_CHAINS="${DESIGN_CHAINS:-B}"
DESIGN_INDEX="${DESIGN_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
TOP_N="${TOP_N:-10000}"
NUM_SEQ_PER_TARGET="${NUM_SEQ_PER_TARGET:-10000}"
SAMPLING_TEMP="${SAMPLING_TEMP:-0.3 0.4 0.5}"
BATCH_SIZE="${BATCH_SIZE:-1}"

# Derive random seed from job/time if not set
if [ -z "${SEED:-}" ]; then
  _jid="${SLURM_JOB_ID:-0}"; _tid="${SLURM_ARRAY_TASK_ID:-0}"
  SEED=$(( ( $(date +%s) ^ $$ ^ (_jid * 65537) ^ (_tid * 131071) ^ $RANDOM ) & 2147483647 ))
fi

# Native 6A95 cysteine positions (PDB resseq on chain B — the disulfide knot)
FIXED_CYS_MODE="${FIXED_CYS_MODE:-resseq}"
FIXED_CYS_RESSEQ="${FIXED_CYS_RESSEQ:-13 20 25 26 40 42 52 54}"
VERIFY_FIXED_CYS="${VERIFY_FIXED_CYS:-1}"

# ─── Activate MPNN environment ────────────────────────────────────────────────
module load anaconda3/2024 2>/dev/null || true
if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$MPNN_CONDA_ENV"
fi

# ─── Prepare input (optional HETATM strip) ───────────────────────────────────
STRIP_HETATM_FIRST="${STRIP_HETATM_FIRST:-0}"
PDB_FOR_MPNN="$INPUT_PDB"
cp -f "$INPUT_PDB" "$RUN_OUTPUT_DIR/inputs/original_input.pdb"
if [ "$STRIP_HETATM_FIRST" = "1" ]; then
  STRIPPED="$RUN_OUTPUT_DIR/inputs/$(basename "${INPUT_PDB%.*}")_protein_only.pdb"
  python3 "$PIPELINE_ROOT/001_local_strip_glycans.py" "$INPUT_PDB" -o "$STRIPPED"
  PDB_FOR_MPNN="$STRIPPED"
fi

# ─── Fixed positions JSONL (lock the 8 native cysteines) ─────────────────────
MPNN_PREP_DIR="$RUN_OUTPUT_DIR/mpnn_jsonl_prep"
mkdir -p "$MPNN_PREP_DIR/inputs"
cp -f "$PDB_FOR_MPNN" "$MPNN_PREP_DIR/inputs/"
PARSED_JSONL="$MPNN_PREP_DIR/parsed.jsonl"
FIXED_JSONL="$MPNN_PREP_DIR/fixed_positions.jsonl"

if [ ! -f "$SOLUBLE_MPNN_DIR/helper_scripts/parse_multiple_chains.py" ]; then
  echo "ERROR: parse_multiple_chains.py not found in $SOLUBLE_MPNN_DIR/helper_scripts/" >&2; exit 1
fi
if [ ! -f "$SOLUBLE_MPNN_DIR/helper_scripts/make_fixed_positions_dict.py" ]; then
  echo "ERROR: make_fixed_positions_dict.py not found in $SOLUBLE_MPNN_DIR/helper_scripts/" >&2; exit 1
fi

python3 "$SOLUBLE_MPNN_DIR/helper_scripts/parse_multiple_chains.py" \
  --input_path="$MPNN_PREP_DIR/inputs" \
  --output_path="$PARSED_JSONL"

# Map PDB residue sequence numbers → MPNN 1-based indices
if [ "$FIXED_CYS_MODE" = "ordinal" ]; then
  MPNN_FIXED_POS_LIST="$FIXED_CYS_RESSEQ"
else
  _map_cmd=(python3 "$PIPELINE_ROOT/helpers/pdb_chain_residues_to_mpnn_indices.py" "$PDB_FOR_MPNN" "$DESIGN_CHAINS" --resseq)
  read -r -a _cys_rs <<< "$FIXED_CYS_RESSEQ"
  for x in "${_cys_rs[@]}"; do _map_cmd+=("$x"); done
  if [ "${VERIFY_FIXED_CYS:-1}" = "1" ]; then _map_cmd+=(--verify-cys); fi
  MPNN_FIXED_POS_LIST="$("${_map_cmd[@]}")"
fi
echo "[prep] Fixed cysteine MPNN indices (chain $DESIGN_CHAINS, 1-based): $MPNN_FIXED_POS_LIST"

python3 "$SOLUBLE_MPNN_DIR/helper_scripts/make_fixed_positions_dict.py" \
  --input_path="$PARSED_JSONL" \
  --output_path="$FIXED_JSONL" \
  --chain_list "$DESIGN_CHAINS" \
  --position_list "$MPNN_FIXED_POS_LIST"

# ─── MPNN output folder ───────────────────────────────────────────────────────
MPNN_OUTPUT_SUBDIR="${MPNN_OUTPUT_SUBDIR:-6a95_toxin_soluble_cys_${RUN_ID}}"
OUT_FOLDER="${OUT_FOLDER:-$MPNN_DIR/outputs/$MPNN_OUTPUT_SUBDIR}"
mkdir -p "$OUT_FOLDER/seqs"

PIPELINE_CSV="$RUN_OUTPUT_DIR/pipeline_data.csv"

# srun when inside Slurm, plain python otherwise
if [ -n "${SLURM_JOB_ID:-}" ] && command -v srun >/dev/null 2>&1; then
  LAUNCH=(srun)
else
  LAUNCH=()
fi

# ─── Initialise pipeline CSV ──────────────────────────────────────────────────
python3 "$PIPELINE_ROOT/helpers/pipeline_data.py" init \
  --csv "$PIPELINE_CSV" \
  --run-id "$RUN_ID" \
  --contig "MPNN pdb_path_chains=${DESIGN_CHAINS} (receptor chains fixed)" \
  --hotspots "" \
  --input-pdb "$(abspath "$PDB_FOR_MPNN")" \
  --num-designs 1 \
  --pipeline-variant "mpnn_6a95_toxin_soluble_cysfixed"

echo "============================================================"
echo " SolubleMPNN — 6A95 chain B, fixed Cys, soluble weights"
echo " RUN_ID:     $RUN_ID"
echo " Input PDB:  $PDB_FOR_MPNN"
echo " Out folder: $OUT_FOLDER"
echo " Weights:    ${PATH_TO_MODEL_WEIGHTS}${SOLUBLE_MODEL_NAME}.pt"
echo " Fixed pos:  $MPNN_FIXED_POS_LIST"
echo " Temps:      $SAMPLING_TEMP   Seqs: $NUM_SEQ_PER_TARGET   Seed: $SEED"
echo "============================================================"

cd "$MPNN_DIR"

# shellcheck disable=SC2086
"${LAUNCH[@]}" python protein_mpnn_run.py \
  --path_to_model_weights "$PATH_TO_MODEL_WEIGHTS" \
  --model_name "$SOLUBLE_MODEL_NAME" \
  --pdb_path "$PDB_FOR_MPNN" \
  --pdb_path_chains $DESIGN_CHAINS \
  --fixed_positions_jsonl "$FIXED_JSONL" \
  --out_folder "$OUT_FOLDER" \
  --num_seq_per_target "$NUM_SEQ_PER_TARGET" \
  --sampling_temp "$SAMPLING_TEMP" \
  --seed "$SEED" \
  --batch_size "$BATCH_SIZE"

cd "$PIPELINE_ROOT"

# ─── Collect results ──────────────────────────────────────────────────────────
FA="$(find "$OUT_FOLDER" -name '*.fa' -type f 2>/dev/null | head -1)"
if [ -z "$FA" ] || [ ! -s "$FA" ]; then
  echo "ERROR: No non-empty .fa found under $OUT_FOLDER" >&2; exit 1
fi
FA="$(abspath "$FA")"

python3 "$PIPELINE_ROOT/helpers/pipeline_data.py" mpnn-one \
  --csv "$PIPELINE_CSV" --run-id "$RUN_ID" \
  --design-index "$DESIGN_INDEX" --fa "$FA"

METRICS_JSON="$RUN_OUTPUT_DIR/metrics_summary.json"
METRICS_CSV="$RUN_OUTPUT_DIR/metrics_per_sequence.csv"
python3 "$PIPELINE_ROOT/helpers/summarize_mpnn_outputs.py" "$OUT_FOLDER" \
  -o "$METRICS_JSON" --csv-out "$METRICS_CSV"

RANK_OUT="$RUN_OUTPUT_DIR/top_ranked_mpnn.fasta"
if [ -f "$PIPELINE_ROOT/helpers/rank_designs.py" ]; then
  (cd "$MPNN_DIR" && python "$PIPELINE_ROOT/helpers/rank_designs.py" \
    --output-subdir "$MPNN_OUTPUT_SUBDIR" -o "$RANK_OUT" -n "$TOP_N") \
    || echo "WARN: rank_designs.py failed (non-fatal)"
fi

echo ""
echo "Done."
echo "  pipeline_data.csv: $PIPELINE_CSV"
echo "  Metrics:           $METRICS_JSON"
echo "  Top FASTA:         $RANK_OUT"
echo ""
echo "Next steps:"
echo "  004_local_csv_designs_to_colabfold_fastas.py  — split FASTA for ColabFold submission"
echo "  Then submit to AlphaFold Server or ColabFold (Step 005)"
