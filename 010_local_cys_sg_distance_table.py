#!/usr/bin/env python3
"""
Pairwise cysteine SG–SG distances (Å) for a PDB or mmCIF.

AlphaFold / ColabFold outputs usually do not declare disulfides in ``struct_conn``;
this script lists all CYS sulfur atoms and their Euclidean distances so you can
check cystine-knot / disulfide geometry (typical S–S ~2.0–2.1 Å).

Requires: biopython, numpy

Examples:
  python cys_sg_distance_table.py model_1.cif
  python cys_sg_distance_table.py model_1.cif --chain A -o cys_distances.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

try:
    from Bio.PDB import MMCIFParser, PDBParser, Structure
except ImportError as e:
    print("Requires biopython: pip install biopython", file=sys.stderr)
    raise SystemExit(1) from e


def _load_structure(path: Path) -> Structure.Structure:
    suf = path.suffix.lower()
    if suf in (".cif", ".mmcif"):
        p = MMCIFParser(QUIET=True)
    else:
        p = PDBParser(QUIET=True)
    return p.get_structure(path.stem, str(path))


def _sg_atoms(structure: Structure.Structure, chain_filter: str | None, model_id: int = 0):
    """Return list of (label, np.ndarray shape (3,)) for each cysteine SG."""
    model = structure[model_id]
    out: list[tuple[str, np.ndarray]] = []
    for chain in model:
        cid = chain.id
        if chain_filter is not None and cid != chain_filter:
            continue
        for res in chain:
            if res.id[0] != " ":
                continue
            if res.get_resname() != "CYS":
                continue
            if "SG" not in res:
                continue
            het, seqnum, icode = res.id
            ic = icode.strip() or ""
            label = f"{cid}:{seqnum}{ic}"
            coord = np.array(res["SG"].get_coord(), dtype=float)
            out.append((label, coord))
    return out


def _format_table(labels: list[str], dist: np.ndarray, float_width: int = 8, prec: int = 3) -> str:
    w = max(10, max((len(x) for x in labels), default=8))
    lines = []
    header = f"{'':<{w}}" + "".join(f"{lab:>{float_width}}" for lab in labels)
    lines.append(header)
    for i, li in enumerate(labels):
        row = f"{li:<{w}}" + "".join(f"{dist[i, j]:>{float_width}.{prec}f}" for j in range(len(labels)))
        lines.append(row)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structure", type=Path, help="PDB or mmCIF path")
    ap.add_argument("--chain", default=None, help="Only this chain ID (default: all chains)")
    ap.add_argument("-o", "--csv-out", type=Path, help="Write full matrix CSV with row/column labels")
    ap.add_argument(
        "--near-cutoff",
        type=float,
        default=3.0,
        help="List unordered SG pairs with distance <= this (Å); disulfide candidates often < ~2.5 (default: 3.0)",
    )
    args = ap.parse_args()

    if not args.structure.is_file():
        print(f"ERROR: not found: {args.structure}", file=sys.stderr)
        return 1

    s = _load_structure(args.structure)
    pairs = _sg_atoms(s, args.chain)
    if len(pairs) < 1:
        print("No cysteine SG atoms found.", file=sys.stderr)
        return 1

    labels = [p[0] for p in pairs]
    coords = np.stack([p[1] for p in pairs], axis=0)
    # pairwise distances
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))

    print(f"# {args.structure}")
    print(f"# n_cys_SG = {len(labels)}")
    if args.chain:
        print(f"# chain filter = {args.chain!r}")
    print()

    print(_format_table(labels, dist))
    print()

    # Near pairs (i < j), sorted by distance
    near = []
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(dist[i, j])
            if d <= args.near_cutoff:
                near.append((d, labels[i], labels[j]))
    near.sort(key=lambda x: x[0])
    print(f"# SG pairs with distance <= {args.near_cutoff:g} Å (sorted)")
    if not near:
        print("(none)")
    else:
        for d, a, b in near:
            tag = "  <- plausible S–S" if d <= 2.5 else ""
            print(f"  {d:7.3f}  {a} — {b}{tag}")
    print()

    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([""] + labels)
            for i, lab in enumerate(labels):
                w.writerow([lab] + [f"{dist[i, j]:.6f}" for j in range(n)])
        print(f"Wrote {args.csv_out}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
