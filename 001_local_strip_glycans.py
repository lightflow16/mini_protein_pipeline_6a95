#!/usr/bin/env python3
"""
Strip glycans and other non-protein HETATM records from a PDB file.
Output: protein-only PDB (ATOM records for standard amino acids only).
Useful for RF Diffusion and other tools that expect clean protein coordinates.
"""
import argparse
import sys
from pathlib import Path

# Standard amino acids (3-letter codes) - keep these
STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


def strip_glycans(input_path: Path, output_path: Path) -> int:
    """Keep only ATOM records for standard amino acids. Drop HETATM."""
    kept = 0
    prev_chain = None
    wrote_ter = False
    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            if line.startswith("ATOM  "):
                res_name = line[17:20].strip()
                if res_name in STANDARD_AA:
                    chain = line[21]
                    if prev_chain is not None and prev_chain != chain:
                        fout.write("TER\n")
                    prev_chain = chain
                    fout.write(line)
                    kept += 1
            elif line.startswith("HETATM"):
                continue
            elif line.startswith("TER") and prev_chain is not None:
                fout.write(line)
        if kept > 0:
            fout.write("TER\nEND\n")
    return kept


def main():
    parser = argparse.ArgumentParser(description="Strip glycans from PDB for RF Diffusion")
    parser.add_argument("input_pdb", type=Path, help="Input PDB (e.g. 6A95.pdb)")
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output PDB (default: <input>_no_glycan.pdb)",
    )
    args = parser.parse_args()

    out = args.output or args.input_pdb.parent / f"{args.input_pdb.stem}_no_glycan.pdb"
    n = strip_glycans(args.input_pdb, out)
    print(f"Kept {n} protein atoms. Wrote: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
