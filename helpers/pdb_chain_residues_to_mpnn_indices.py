#!/usr/bin/env python3
"""
Map PDB residue numbers (author sequence numbers in ATOM records) to ProteinMPNN
1-based indices within a chain.

ProteinMPNN uses the same convention as helper_scripts/make_fixed_positions_dict.py:
the first residue in the chain (after parsing) is index 1, not necessarily PDB resseq 1.

Usage:
  python pdb_chain_residues_to_mpnn_indices.py structure.pdb B --resseq 13 20 25 26 40 42 52 54
  python pdb_chain_residues_to_mpnn_indices.py structure.pdb B --ordinal 13 20 25 26 40 42 52 54

With --verify-cys, checks that each mapped residue is cysteine (3-letter CYS).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parse_chain_atoms(pdb_path: Path, chain_id: str):
    """Return ordered unique (resseq, icode) and resname for standard protein ATOM lines."""
    keys: list[tuple[int, str]] = []
    resname_for: dict[tuple[int, str], str] = {}
    with open(pdb_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            if len(line) < 27:
                continue
            if line[21] != chain_id:
                continue
            resname = line[17:20].strip()
            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            icode = line[26] if len(line) > 26 else " "
            key = (resseq, icode)
            if key not in resname_for:
                keys.append(key)
                resname_for[key] = resname
    keys.sort(key=lambda t: (t[0], t[1]))
    return keys, resname_for


def resseq_to_mpnn_index(ordered_keys: list[tuple[int, str]], resseq: int) -> int | None:
    """First residue with matching author resseq (any insertion code). 1-based MPNN index."""
    for i, (rs, _) in enumerate(ordered_keys):
        if rs == resseq:
            return i + 1
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="PDB residue numbers -> MPNN chain indices")
    ap.add_argument("pdb", type=Path)
    ap.add_argument("chain", help="Single chain ID, e.g. B")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--resseq",
        nargs="+",
        type=int,
        metavar="N",
        help="PDB author residue numbers (columns 23-26) to map",
    )
    g.add_argument(
        "--ordinal",
        nargs="+",
        type=int,
        metavar="K",
        help="Values are already MPNN 1-based indices (pass through with validation)",
    )
    ap.add_argument(
        "--verify-cys",
        action="store_true",
        help="Require each target residue to be CYS",
    )
    args = ap.parse_args()
    chain = args.chain.strip()
    if len(chain) != 1:
        print("ERROR: chain must be a single character", file=sys.stderr)
        return 1

    pdb_path = args.pdb.resolve()
    if not pdb_path.is_file():
        print(f"ERROR: not a file: {pdb_path}", file=sys.stderr)
        return 1

    ordered, resname_for = _parse_chain_atoms(pdb_path, chain)
    if not ordered:
        print(f"ERROR: no ATOM records for chain {chain!r} in {pdb_path}", file=sys.stderr)
        return 1

    indices: list[int] = []
    if args.ordinal is not None:
        n = len(ordered)
        for k in args.ordinal:
            if k < 1 or k > n:
                print(
                    f"ERROR: ordinal {k} out of range for chain length {n}",
                    file=sys.stderr,
                )
                return 1
            indices.append(k)
            if args.verify_cys:
                key = ordered[k - 1]
                rn = resname_for.get(key, "")
                if rn not in ("CYS", "CYX", "CYM"):
                    print(
                        f"ERROR: ordinal {k} -> {key} is {rn!r}, expected cysteine",
                        file=sys.stderr,
                    )
                    return 1
    else:
        for rs in args.resseq:
            ix = resseq_to_mpnn_index(ordered, rs)
            if ix is None:
                print(f"ERROR: no residue with resseq={rs} on chain {chain}", file=sys.stderr)
                return 1
            key = ordered[ix - 1]
            rn = resname_for.get(key, "")
            if args.verify_cys and rn not in ("CYS", "CYX", "CYM"):
                print(
                    f"ERROR: resseq {rs} ({key}) is {rn!r}, expected cysteine",
                    file=sys.stderr,
                )
                return 1
            indices.append(ix)

    print(" ".join(str(i) for i in indices))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
