#!/usr/bin/env python3
"""Merge per-item PyRosetta CSV files into one table."""

import argparse
import csv
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="Directory with per-item CSVs")
    ap.add_argument("-o", "--output", required=True, help="Merged CSV path")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    out_path = Path(args.output)

    rows = []
    for csv_path in sorted(input_dir.glob("*.csv")):
        if csv_path.name == out_path.name:
            continue
        with csv_path.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Skip stray header rows if a file was concatenated badly
                d = (row.get("design") or "").strip()
                idel = (row.get("interface_delta") or "").strip().lower()
                pdg = (row.get("pyrosetta_binding_dG") or "").strip().lower()
                if d.lower() == "design" and (
                    idel == "interface_delta" or pdg == "pyrosetta_binding_dg"
                ):
                    continue
                rows.append(row)

    if not rows:
        print(f"No per-item CSV files found in {input_dir}")
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "design",
        "pyrosetta_binding_dG",
        "pyrosetta_interface_hbonds",
        "pyrosetta_interface_unsat",
        "pyrosetta_interface_sc",
        "pyrosetta_interface_packstat",
        "pyrosetta_interface_hydrophobicity_kd_mean",
        "pyrosetta_status",
        "fa_total_score",
        "bsa",
        "n_contacts",
        "interface_delta",
        "total_score",
        "expected_mpnn_sequence",
        "observed_chain_sequence",
        "sequence_chain_checked",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Merged {len(rows)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
