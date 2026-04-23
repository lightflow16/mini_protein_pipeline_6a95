#!/usr/bin/env python3
"""
Merge a ColabFold / MPNN design PDB with one chain from a receptor PDB (e.g. 6A95).

Typical use: receptor chain A (target) + design chain (often A in AF2 multimer) →
output chains A (receptor) and B (design) for PyRosetta --interface A_B.

Requires: biopython

Examples:
  # One file
  python merge_design_with_receptor_chain.py \\
    --receptor /path/to/6a95.pdb --receptor-chain A \\
    --design /path/to/prediction.pdb --design-chain A \\
    -o merged.pdb

  # All *.pdb in a folder (writes <stem>__merged.pdb)
  python merge_design_with_receptor_chain.py \\
    --receptor /path/to/6a95.pdb --receptor-chain A \\
    --design-dir /path/to/pyrosetta_input_pdbs \\
    --out-dir /path/to/pyrosetta_merged_pdbs \\
    --design-chain A --out-receptor-chain A --out-design-chain B
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

try:
    from Bio.PDB import MMCIFParser, Model, PDBIO, PDBParser, Structure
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


def _chain_ids(structure: Structure.Structure, model_id: int = 0) -> list[str]:
    m = structure[model_id]
    return sorted(m.child_dict.keys(), key=lambda x: (len(x), x))


def _get_chain(structure: Structure.Structure, chain_id: str, model_id: int = 0):
    m = structure[model_id]
    if chain_id not in m:
        raise KeyError(f"Chain {chain_id!r} not in structure; have {_chain_ids(structure)}")
    return m[chain_id]


def _auto_design_chain(structure: Structure.Structure) -> str:
    ids = _chain_ids(structure)
    if not ids:
        raise ValueError("Design structure has no chains")
    if len(ids) == 1:
        return ids[0]
    raise ValueError(
        f"Design has multiple chains {ids}; pass --design-chain explicitly"
    )


def merge_chains(
    receptor_path: Path,
    receptor_chain: str,
    design_path: Path,
    design_chain: str,
    out_receptor: str,
    out_design: str,
) -> Structure.Structure:
    rec = _load_structure(receptor_path)
    des = _load_structure(design_path)
    rc = deepcopy(_get_chain(rec, receptor_chain))
    rc.id = out_receptor[0]
    dc = deepcopy(_get_chain(des, design_chain))
    dc.id = out_design[0]
    if rc.id == dc.id:
        raise ValueError("Output receptor and design chain IDs must differ")

    model = Model.Model(0)
    model.add(rc)
    model.add(dc)
    merged = Structure.Structure("merged")
    merged.add(model)
    return merged


def write_pdb(structure: Structure.Structure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out_path))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receptor", required=True, type=Path, help="Receptor PDB/mmCIF (e.g. 6A95)")
    ap.add_argument(
        "--receptor-chain",
        default="A",
        help="Chain to take from receptor (default: A)",
    )
    ap.add_argument("--design", type=Path, help="Single design PDB")
    ap.add_argument(
        "--design-dir",
        type=Path,
        help="Process every *.pdb in this directory (batch mode)",
    )
    ap.add_argument(
        "--design-chain",
        default="",
        help="Chain ID in design PDB (default: auto if exactly one chain)",
    )
    ap.add_argument(
        "--out-receptor-chain",
        default="A",
        help="Chain ID for receptor in output (default: A)",
    )
    ap.add_argument(
        "--out-design-chain",
        default="B",
        help="Chain ID for design in output (default: B)",
    )
    ap.add_argument("-o", "--output", type=Path, help="Output PDB (single-design mode only)")
    ap.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory for batch mode (default: design-dir/../<name>_merged)",
    )
    ap.add_argument(
        "--suffix",
        default="__merged",
        help="Batch: output name = <stem><suffix>.pdb (default: __merged)",
    )
    args = ap.parse_args()

    if not args.receptor.is_file():
        print(f"ERROR: receptor not found: {args.receptor}", file=sys.stderr)
        return 1

    if bool(args.design) == bool(args.design_dir):
        print("ERROR: specify exactly one of --design or --design-dir", file=sys.stderr)
        return 1

    def resolve_design_chain(dpath: Path) -> str:
        if args.design_chain.strip():
            return args.design_chain.strip()
        des = _load_structure(dpath)
        return _auto_design_chain(des)

    if args.design:
        if not args.output:
            print("ERROR: -o/--output required with --design", file=sys.stderr)
            return 1
        dchain = resolve_design_chain(args.design)
        m = merge_chains(
            args.receptor,
            args.receptor_chain,
            args.design,
            dchain,
            args.out_receptor_chain,
            args.out_design_chain,
        )
        write_pdb(m, args.output)
        print(f"Wrote {args.output}")
        return 0

    # Batch
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = args.design_dir.parent / f"{args.design_dir.name}_merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdbs = sorted(args.design_dir.glob("*.pdb"))
    if not pdbs:
        print(f"No .pdb files in {args.design_dir}", file=sys.stderr)
        return 1
    ok = 0
    for dpath in pdbs:
        try:
            dchain = resolve_design_chain(dpath)
            m = merge_chains(
                args.receptor,
                args.receptor_chain,
                dpath,
                dchain,
                args.out_receptor_chain,
                args.out_design_chain,
            )
            op = out_dir / f"{dpath.stem}{args.suffix}.pdb"
            write_pdb(m, op)
            print(op)
            ok += 1
        except Exception as e:
            print(f"SKIP {dpath.name}: {e}", file=sys.stderr)
    print(f"Merged {ok}/{len(pdbs)} structures → {out_dir}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
