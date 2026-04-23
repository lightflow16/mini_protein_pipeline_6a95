# Step 005 — Structure Prediction (AlphaFold Server or ColabFold)

This step folds the MPNN-designed sequences using AlphaFold Server or ColabFold.
It runs **online** (no local GPU required for this step).

---

## What you have after Step 004

`004_local_csv_designs_to_colabfold_fastas.py` produced a folder of individual `.fa`
files — one FASTA per design, e.g.:

```
colabfold_input_fastas/
  001__6a95_toxin_soluble_design_00001.fa
  002__6a95_toxin_soluble_design_00002.fa
  ...
```

---

## Option A — AlphaFold Server (recommended, free, no GPU needed)

1. Go to [https://alphafoldserver.com](https://alphafoldserver.com)
2. For each `.fa` file (or batches up to the server limit):
   - Paste the sequence from the file
   - Set job name to the filename stem (e.g. `001__6a95_toxin_soluble_design_00001`)
   - Submit
3. Download results: each job produces a folder containing:
   - `fold_*_model_N.cif`  — predicted structures (models 0–4)
   - `fold_*_full_data_N.json` — per-residue pLDDT + PAE matrices
   - `fold_*_job_request.json` — job metadata

**Organise results** in dated subfolders, e.g.:
```
output/alphafold_server/
  16apr2026/
    t05_soluble/   <- results for T=0.5 cohort
    t08_soluble/   <- results for T=0.8 cohort
```

This folder layout is used by `006_local_build_af3_manifest.py`.

---

## Option B — ColabFold (Google Colab, free GPU)

1. Open: [https://colab.research.google.com/github/sokrypton/ColabFold/blob/main/AlphaFold2.ipynb](https://colab.research.google.com/github/sokrypton/ColabFold/blob/main/AlphaFold2.ipynb)
2. Upload your FASTA files or paste sequences
3. Enable multimer mode if submitting design + receptor complex
4. Download `.pdb` / `.cif` results

---

## Option C — ColabFold local (HPC, requires MMseqs2 + GPU)

```bash
# Install: https://github.com/YoshitakaMo/localcolabfold
colabfold_batch input_fastas/ colabfold_output/ --model-type alphafold2_multimer_v3
```

---

## After folding — proceed to Step 006

Collect all downloaded CIF folders under a single dated root, then run:

```bash
python 006_local_build_af3_manifest.py \
  --input-csv data/inputs/colabfold_top200_ranked_cys_native_match.csv \
  --af3-root output/alphafold_server/16apr2026 \
  --output-csv data/inputs/my_designs_af3_manifest.csv
```

The manifest CSV links each design to its fold results, pLDDT scores,
disulfide-loop confidence, and merge eligibility for downstream steps.
