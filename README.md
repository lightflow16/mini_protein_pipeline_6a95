# 6A95 Mini-Protein Design Pipeline

End-to-end pipeline for designing cysteine-knotted mini-proteins that mimic the DC1A toxin binding pose on the NavPaS sodium channel (PDB: [6A95](https://www.rcsb.org/structure/6A95)).

**Input:** `6A95.pdb`  
**Output:** Ranked table of designed sequences with predicted structures, RMSD vs native, disulfide geometry, and PyRosetta interface binding energies.

---

## Pipeline at a glance

| Step | Script | Where | What it does |
|------|--------|--------|-------------|
| Env 1 | `envs/001_hpc_setup_rfdiffusion_env.sh` | HPC login node | Create SE3nv conda env for RFdiffusion |
| Env 2 | `envs/002_hpc_setup_mpnn_env.sh` | HPC login node | Create mlfold conda env for ProteinMPNN |
| Env 3 | `envs/003_hpc_setup_pyrosetta_env.sh` | HPC login node | Create pyrosetta conda env |
| 001 | `001_local_strip_glycans.py` | Local | Strip glycans/HETATM from 6A95.pdb |
| 002 | `002_hpc_run_rfdiffusion_6a95.sh` | HPC (GPU) | RF Diffusion: generate backbone scaffolds |
| 003 | `003_hpc_run_solublempnn_6a95_cysfixed.sh` | HPC (GPU) | SolubleMPNN: design sequences, cysteines fixed |
| 004 | `004_local_csv_designs_to_colabfold_fastas.py` | Local | Split MPNN FASTA → one file per design |
| 005 | `005_colab_alphafold_server_instructions.md` | AlphaFold Server / Colab | Fold designs (online) |
| 006 | `006_local_build_af3_manifest.py` | Local | Build manifest from AF3 fold results |
| 007 | `007_local_build_three_t_manifests.py` | Local | Merge manifests from all MPNN temperatures |
| 008 | `008_local_merge_design_with_receptor.py` | Local | Merge predicted toxin with 6A95 chain A |
| 009 | `009_local_rmsd_vs_native_chain.py` | Local | CA RMSD vs native 6A95 chain B |
| 010 | `010_local_cys_sg_distance_table.py` | Local | Cysteine Sγ–Sγ distances (disulfide check) |
| 011 | `011_hpc_setup_and_submit_pyrosetta.sh` | HPC (CPU) | PyRosetta interface binding energy (array) |
| 013 | `013_local_merge_binding_energy_csv.py` | Local | Merge per-PDB binding energy CSVs |
| 014 | `014_local_build_selection_summary.py` | Local | Rank and select top designs |

---

## Quick start

### Step 0 — One-time environment setup (HPC, login node)

Clone the required tools first:

```bash
# RFdiffusion
git clone https://github.com/RosettaCommons/RFdiffusion $HOME/tools/RFDiffusion/rfdiffusion
bash $HOME/tools/RFDiffusion/rfdiffusion/scripts/download_models.sh $HOME/rfd_scratch/models

# ProteinMPNN + SolubleMPNN weights
git clone https://github.com/dauparas/ProteinMPNN $HOME/tools/ProteinMPNN
# Download soluble_model_weights/ — see https://github.com/dauparas/ProteinMPNN#solublempnn
```

Then create the conda environments:

```bash
bash envs/001_hpc_setup_rfdiffusion_env.sh   # SE3nv
bash envs/002_hpc_setup_mpnn_env.sh          # mlfold
bash envs/003_hpc_setup_pyrosetta_env.sh     # pyrosetta
```

### Step 0b — Configure your paths

Edit `configs/pipeline_6a95.env` and set the paths for your system:

```bash
RFD_DIR=$HOME/tools/RFDiffusion/rfdiffusion
MPNN_DIR=$HOME/tools/ProteinMPNN
RFD_SCRATCH=$HOME/rfd_scratch
```

Then on every session before running HPC jobs:

```bash
source configs/pipeline_6a95.env
```

### Step 0c — Python packages for local steps

```bash
pip install -r requirements_local.txt
```

---

### Step 001 — Strip glycans from 6A95 (local)

```bash
python 001_local_strip_glycans.py 6A95.pdb -o 6A95_protein_only.pdb
```

> Downloads `6A95.pdb` from [RCSB](https://www.rcsb.org/structure/6A95) if you don't have it.

---

### Step 002 — RF Diffusion: backbone scaffold generation (HPC, GPU)

```bash
source configs/pipeline_6a95.env

# Submit single job:
sbatch 002_hpc_run_rfdiffusion_6a95.sh /path/to/6A95_protein_only.pdb

# Or set env var:
export RFD_INPUT_PDB=/path/to/6A95_protein_only.pdb
sbatch 002_hpc_run_rfdiffusion_6a95.sh
```

**Output:** PDB scaffolds in `$RFD_SCRATCH/my_beta_designs/<RUN_ID>/`

---

### Step 003 — SolubleMPNN: sequence design with fixed cysteines (HPC, GPU)

```bash
# Single scaffold:
sbatch 003_hpc_run_solublempnn_6a95_cysfixed.sh /path/to/scaffold_0.pdb

# Array for all scaffolds (recommended):
ls $RFD_SCRATCH/my_beta_designs/<RUN_ID>/*.pdb > pdb_list.txt
export INPUT_PDB_LIST=pdb_list.txt
sbatch --array=0-$(( $(wc -l < pdb_list.txt) - 1 )) \
  003_hpc_run_solublempnn_6a95_cysfixed.sh
```

**Key parameters (set in `configs/pipeline_6a95.env`):**
- `FIXED_CYS_RESSEQ="13 20 25 26 40 42 52 54"` — native 6A95 chain B cysteine positions (locked)
- `SAMPLING_TEMP="0.3 0.4 0.5"` — three temperatures for sequence diversity
- `NUM_SEQ_PER_TARGET=10000` — sequences per scaffold

**Output:** `$MPNN_DIR/outputs/6a95_toxin_soluble_cys_<RUN_ID>/seqs/*.fa`

---

### Step 004 — Prepare ColabFold FASTAs (local)

```bash
python 004_local_csv_designs_to_colabfold_fastas.py \
  -i path/to/consolidated_mpnn_designs.csv \
  -o colabfold_input_fastas/ \
  --header-style sr_no_chunk
```

---

### Step 005 — Structure prediction (AlphaFold Server or ColabFold)

See `005_colab_alphafold_server_instructions.md` for detailed instructions.

Submit each `.fa` file to [https://alphafoldserver.com](https://alphafoldserver.com) or ColabFold.  
Download results into: `output/alphafold_server/<date>/<cohort>/`

---

### Step 006 — Build AF3 manifest (local)

```bash
python 006_local_build_af3_manifest.py \
  --input-csv data/inputs/my_designs_top200.csv \
  --af3-root output/alphafold_server/16apr2026/t05_soluble \
  --output-csv data/inputs/my_designs_af3_manifest.csv
```

---

### Step 007 — Combine multi-temperature manifests (local)

```bash
python 007_local_build_three_t_manifests.py \
  --af3-root output/alphafold_server/16apr2026 \
  --input-csvs data/inputs/top200_T04.csv data/inputs/top200_T05.csv data/inputs/top200_T08.csv \
  --output-manifests data/inputs/T04_manifest.csv data/inputs/T05_manifest.csv data/inputs/T08_manifest.csv \
  --af3-subdirs t04_soluble t05_soluble t08_soluble \
  --combined-output data/inputs/all_three_t_manifest.csv
```

---

### Step 008 — Merge design with 6A95 receptor chain A (local)

```bash
python 008_local_merge_design_with_receptor.py \
  --receptor 6A95.pdb --receptor-chain A \
  --design-dir output/alphafold_server/16apr2026/t05_soluble/ \
  --out-dir pyrosetta_input_pdbs/ \
  --design-chain A --out-receptor-chain A --out-design-chain B
```

---

### Step 009 — RMSD vs native chain B (local)

```bash
python 009_local_rmsd_vs_native_chain.py \
  --native 6A95.pdb --ref-chain B \
  --predict-dir pyrosetta_input_pdbs/ --mobile-chain B \
  -o output/rmsd_vs_native_chainB.csv
```

---

### Step 010 — Cysteine Sγ–Sγ distance check (local)

```bash
python 010_local_cys_sg_distance_table.py model_1.cif --chain A -o cys_distances.csv
```

---

### Step 011 — PyRosetta binding energy (HPC, CPU array)

```bash
export PDBS_DIR=/path/to/pyrosetta_input_pdbs
sbatch 011_hpc_setup_and_submit_pyrosetta.sh
```

**Output:** `validation/pyrosetta_pdbs_<timestamp>/binding_energies_merged.csv`

---

### Step 013 — Merge binding energy CSVs (local, if needed)

```bash
python 013_local_merge_binding_energy_csv.py \
  --input-dir validation/pyrosetta_pdbs_20260416_143022/ \
  -o output/binding_energies_merged.csv
```

---

### Step 014 — Build selection summary / final ranked table (local)

```bash
python 014_local_build_selection_summary.py \
  --manifest data/inputs/all_three_t_manifest.csv \
  --metrics-root output/alphafold_server \
  --top 20 \
  -o output/reports/selection_summary_top20.csv
```

---

## File layout

```
github_pipeline/
├── README.md
├── requirements_local.txt
├── configs/
│   ├── pipeline_6a95.env        ← Edit YOUR paths here
│   └── filter_config.yaml       ← Validation thresholds
├── envs/
│   ├── 001_hpc_setup_rfdiffusion_env.sh
│   ├── 002_hpc_setup_mpnn_env.sh
│   └── 003_hpc_setup_pyrosetta_env.sh
├── helpers/                     ← Shared utility modules (no step number)
│   ├── pipeline_data.py
│   ├── compute_binding_energy.py
│   ├── merge_binding_energy_csv.py
│   ├── summarize_mpnn_outputs.py
│   ├── rank_designs.py
│   ├── pdb_chain_residues_to_mpnn_indices.py
│   ├── validate_and_filter.py
│   ├── align_toxin_cif_to_6a95_native_site.py
│   ├── run_pyrosetta_array_task.py
│   ├── run_binding_energy_array.sh
│   └── resolve_pyrosetta_python.sh
├── 001_local_strip_glycans.py
├── 002_hpc_run_rfdiffusion_6a95.sh
├── 003_hpc_run_solublempnn_6a95_cysfixed.sh
├── 004_local_csv_designs_to_colabfold_fastas.py
├── 005_colab_alphafold_server_instructions.md
├── 006_local_build_af3_manifest.py
├── 007_local_build_three_t_manifests.py
├── 008_local_merge_design_with_receptor.py
├── 009_local_rmsd_vs_native_chain.py
├── 010_local_cys_sg_distance_table.py
├── 011_hpc_setup_and_submit_pyrosetta.sh
├── 013_local_merge_binding_energy_csv.py
└── 014_local_build_selection_summary.py
```

---

## Biology reference

| Feature | Value |
|---------|-------|
| Target complex | 6A95: NavPaS (chain A) + DC1A toxin (chain B) |
| Design target | Mimic DC1A toxin fold and binding pose |
| Chain B length | 57 residues |
| Native disulfide knot | C13–C26, C20–C40, C25–C54, C42–C52 (PDB resseq) |
| Design region | 50–70 new residues (scaffolded by RFdiffusion) |
| Fixed hotspots | B41, B21, B44, B55, B16, B56 (key receptor contacts) |
| MPNN temperatures | T=0.3 (conservative), T=0.4, T=0.5 (more diverse) |

---

## Citation

If you use this pipeline, please cite:

- **RFdiffusion**: Watson et al. *Nature* (2023). https://doi.org/10.1038/s41586-023-06415-8
- **ProteinMPNN/SolubleMPNN**: Dauparas et al. *Science* (2022). https://doi.org/10.1126/science.add2187
- **AlphaFold2/ColabFold**: Jumper et al. *Nature* (2021); Mirdita et al. *Nature Methods* (2022)
- **PyRosetta**: Chaudhury et al. *Bioinformatics* (2010)
