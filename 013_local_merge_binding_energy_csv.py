#!/usr/bin/env python3
"""
Merge per-PDB PyRosetta binding energy CSVs into one table.

WHAT IT DOES:
  Reads every *.csv file in an input directory (written by compute_binding_energy.py
  for individual PDBs from the Slurm array in step 011) and concatenates them into
  one merged CSV suitable for downstream selection.

This script is a thin wrapper around helpers/merge_binding_energy_csv.py.
You can also run that helper directly.

USAGE:
  python 013_local_merge_binding_energy_csv.py \\
    --input-dir validation/pyrosetta_pdbs_20260416_143022 \\
    -o output/binding_energies_merged.csv

  # Or use the helper directly:
  python helpers/merge_binding_energy_csv.py \\
    --input-dir validation/pyrosetta_pdbs_20260416_143022 \\
    -o output/binding_energies_merged.csv
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True, type=Path,
                    help="Directory containing per-PDB energy CSVs (from step 011 array jobs)")
    ap.add_argument("-o", "--output", required=True, type=Path,
                    help="Path for merged output CSV")
    args = ap.parse_args()

    helper = HERE / "helpers" / "merge_binding_energy_csv.py"
    if not helper.is_file():
        print(f"ERROR: helpers/merge_binding_energy_csv.py not found at {helper}", file=sys.stderr)
        return 1

    cmd = [sys.executable, str(helper), "--input-dir", str(args.input_dir), "-o", str(args.output)]
    print("Running:", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode == 0:
        print(f"\nMerged binding energies written to: {args.output}")
        print("\nNext step: python 014_local_build_selection_summary.py")
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
