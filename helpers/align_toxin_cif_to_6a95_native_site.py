#!/usr/bin/env python3
"""
Place an AlphaFold Server (or any) single-chain toxin mmCIF onto the native 6A95 site:

  1. Superpose predicted toxin CA onto PDB 6A95 chain B (same pose family as native).
  2. Build complex: chain A = 6A95 receptor, chain B = transformed toxin.
  3. Report AF confidence JSON (pTM, chain pTM, etc.) if present next to the model.
  4. Report pseudo-DockQ-style metrics vs full native 6A95 (after receptor CA superposition).

Requires: biopython

Example:
  python align_toxin_cif_to_6a95_native_site.py \\
    --toxin-cif path/to/fold_*_model_1.cif \\
    --af-result-dir path/to/same_folder_as_json \\
    -o merged_6a95_site.pdb --metrics-out metrics.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from copy import deepcopy
from pathlib import Path

import numpy as np

try:
    from Bio.PDB import MMCIFParser, Model, PDBIO, PDBParser, Structure, Superimposer
    from Bio.PDB.Polypeptide import is_aa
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


def _chain_ca_atoms(structure: Structure.Structure, chain_id: str, model_id: int = 0):
    model = structure[model_id]
    if chain_id not in model:
        raise KeyError(f"Chain {chain_id!r} not in structure")
    chain = model[chain_id]
    atoms = []
    for res in chain:
        if res.id[0] != " ":
            continue
        if not is_aa(res, standard=True):
            continue
        if "CA" in res:
            atoms.append(res["CA"])
    if len(atoms) < 3:
        raise ValueError(f"Fewer than 3 CA atoms in chain {chain_id!r}")
    return atoms


def _chain_ca_by_residue_id(structure: Structure.Structure, chain_id: str, model_id: int = 0):
    """Map residue id tuple -> CA atom for standard residues."""
    model = structure[model_id]
    chain = model[chain_id]
    out: dict = {}
    for res in chain:
        if res.id[0] != " ":
            continue
        if not is_aa(res, standard=True):
            continue
        if "CA" in res:
            out[res.id] = res["CA"]
    return out


def _paired_ca_superpose_atoms(
    native: Structure.Structure,
    native_tox_chain: str,
    toxin: Structure.Structure,
    toxin_chain: str,
    *,
    require_same_length: bool,
) -> tuple[list, list, int, int, int]:
    """
    Returns (ref_ca_atoms, mob_ca_atoms, n_paired, n_native, n_toxin).
    If require_same_length and counts differ, raise. Else pair by shared residue numbers/insertion codes.
    """
    nat_map = _chain_ca_by_residue_id(native, native_tox_chain)
    tox_map = _chain_ca_by_residue_id(toxin, toxin_chain)
    n_nat, n_tox = len(nat_map), len(tox_map)
    if require_same_length and n_nat != n_tox:
        raise ValueError(
            f"Toxin CA count {n_tox} != native chain {native_tox_chain!r} CA count {n_nat}. "
            "Pass --pair-by-residue-id to align on overlapping residue numbers."
        )
    common = sorted(set(nat_map.keys()) & set(tox_map.keys()))
    if len(common) < 3:
        raise ValueError(
            f"Need >=3 shared residue IDs for superposition; got {len(common)} "
            f"(native {n_nat} CA, toxin {n_tox} CA)."
        )
    ref_atoms = [nat_map[k] for k in common]
    mob_atoms = [tox_map[k] for k in common]
    return ref_atoms, mob_atoms, len(common), n_nat, n_tox


def download_6a95_cif(dest: Path) -> Path:
    url = "https://files.rcsb.org/download/6A95.cif"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as r:
        dest.write_bytes(r.read())
    return dest


def _kabsch_rotate_translate(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return R (3,3), t (3,) mapping mobile -> target: target ~ mobile @ R.T + t."""
    c_m = mobile.mean(axis=0)
    c_t = target.mean(axis=0)
    p = mobile - c_m
    q = target - c_t
    c = np.dot(p.T, q)
    v, s, w = np.linalg.svd(c)
    d = (np.linalg.det(np.dot(w.T, v.T)) < 0.0).astype(float)
    d = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0 - 2.0 * d]])
    r = np.dot(w.T, np.dot(d, v.T))
    t = c_t - np.dot(c_m, r.T)
    return r, t


def _apply_rt_to_atoms(atoms, r: np.ndarray, t: np.ndarray) -> None:
    for atom in atoms:
        c = atom.get_coord()
        atom.set_coord(np.dot(c, r.T) + t)


def _ca_coord_matrix(atoms) -> np.ndarray:
    return np.array([a.get_coord() for a in atoms], dtype=float)


def pseudo_dockq_after_receptor_superpose(
    native_path: Path,
    merged_path: Path,
    *,
    rec_chain: str,
    bind_chain: str,
    contact_cutoff_A: float,
) -> dict:
    """CAPRI-style pseudo-DockQ (same spirit as scripts/colabfold_fold_metrics_scan.py)."""
    nat = _load_structure(native_path)
    prd = _load_structure(merged_path)

    nat_a = _chain_ca_by_residue_id(nat, rec_chain)
    nat_b = _chain_ca_by_residue_id(nat, bind_chain)
    prd_a = _chain_ca_by_residue_id(prd, rec_chain)
    prd_b = _chain_ca_by_residue_id(prd, bind_chain)

    common_a = sorted(set(nat_a.keys()) & set(prd_a.keys()))
    common_b = sorted(set(nat_b.keys()) & set(prd_b.keys()))
    if len(common_a) < 3:
        return {"pseudo_dockq_error": f"too_few_shared_CA_receptor: {len(common_a)}"}
    if not common_b:
        return {"pseudo_dockq_error": "no_shared_CA_binder"}

    def rows(atom_map, keys):
        return np.array([atom_map[k].get_coord() for k in keys], dtype=float)

    ca_r_a = rows(nat_a, common_a)
    ca_p_a = rows(prd_a, common_a)
    ca_r_b = rows(nat_b, common_b)
    ca_p_b = rows(prd_b, common_b)

    r, t = _kabsch_rotate_translate(ca_p_a, ca_r_a)
    ca_p_a_t = ca_p_a @ r.T + t
    ca_p_b_t = ca_p_b @ r.T + t

    # Index maps: position in native B array -> residue key (for interface on native)
    idx_r_a = {k: i for i, k in enumerate(common_a)}
    idx_r_b = {k: i for i, k in enumerate(common_b)}

    native_contacts: list[tuple[int, int]] = []
    for kb, ib in idx_r_b.items():
        for ka, ia in idx_r_a.items():
            if float(np.linalg.norm(ca_r_b[ib] - ca_r_a[ia])) < contact_cutoff_A:
                native_contacts.append((ib, ia))
    n_n = len(native_contacts)
    recovered = 0
    for bi, aj in native_contacts:
        if float(np.linalg.norm(ca_p_b_t[bi] - ca_p_a_t[aj])) < contact_cutoff_A:
            recovered += 1
    fnat = recovered / n_n if n_n else 0.0

    d2_b = np.sum((ca_p_b_t - ca_r_b) ** 2, axis=1)
    lrms = float(np.sqrt(np.mean(d2_b)))

    iface_b = {bi for bi, _ in native_contacts}
    if iface_b:
        irms_list = [float(np.linalg.norm(ca_p_b_t[bi] - ca_r_b[bi])) for bi in iface_b]
        irms = float(np.mean(irms_list))
    else:
        irms = lrms

    f1 = 1.0 / (1.0 + (irms / 1.5) ** 2)
    f2 = 1.0 / (1.0 + (lrms / 8.5) ** 2)
    pseudo_dockq = (fnat + f1 + f2) / 3.0

    return {
        "pseudo_dockq_fnat": fnat,
        "pseudo_dockq_lrms_binder_ca_A": lrms,
        "pseudo_dockq_irms_interface_ca_A": irms,
        "pseudo_dockq_score": pseudo_dockq,
        "pseudo_dockq_native_contacts_n": float(n_n),
        "pseudo_dockq_contact_cutoff_A": contact_cutoff_A,
        "pseudo_dockq_n_ca_matched_receptor": float(len(common_a)),
        "pseudo_dockq_n_ca_matched_binder": float(len(common_b)),
    }


def _infer_confidence_json(toxin_cif: Path) -> Path | None:
    m = re.search(r"model_(\d+)\.cif$", toxin_cif.name, re.I)
    if not m:
        return None
    idx = m.group(1)
    p = toxin_cif.parent / f"{toxin_cif.parent.name}_summary_confidences_{idx}.json"
    return p if p.is_file() else None


def merge_aligned_toxin(
    native_path: Path,
    toxin_path: Path,
    *,
    native_rec_chain: str,
    native_tox_chain: str,
    toxin_chain: str,
    out_rec_chain: str,
    out_tox_chain: str,
    strict_positional: bool,
) -> tuple[Structure.Structure, float, dict]:
    native = _load_structure(native_path)
    toxin = _load_structure(toxin_path)

    extra: dict = {}
    ref_ca: list
    mob_ca: list
    if strict_positional:
        ref_ca = _chain_ca_atoms(native, native_tox_chain)
        mob_ca = _chain_ca_atoms(toxin, toxin_chain)
        if len(ref_ca) != len(mob_ca):
            raise ValueError(
                f"Toxin CA count {len(mob_ca)} != native chain {native_tox_chain!r} CA count {len(ref_ca)}. "
                "Omit --strict-positional to pair by residue number, or match lengths."
            )
        extra["superpose_mode"] = "positional_1to1"
        extra["superpose_ca_n_paired"] = len(ref_ca)
    else:
        ref_ca, mob_ca, n_pair, n_nat, n_tox = _paired_ca_superpose_atoms(
            native,
            native_tox_chain,
            toxin,
            toxin_chain,
            require_same_length=False,
        )
        extra["superpose_mode"] = "residue_id_intersection"
        extra["superpose_ca_n_paired"] = n_pair
        extra["superpose_native_toxin_ca_n"] = n_nat
        extra["superpose_predicted_toxin_ca_n"] = n_tox

    sup = Superimposer()
    sup.set_atoms(ref_ca, mob_ca)
    rms_align = float(sup.rms)

    rec = deepcopy(native[0][native_rec_chain])
    rec.id = out_rec_chain[0]
    tox = deepcopy(toxin[0][toxin_chain])
    tox.id = out_tox_chain[0]
    if rec.id == tox.id:
        raise ValueError("Output receptor and toxin chain IDs must differ")

    sup.apply(list(tox.get_atoms()))

    model = Model.Model(0)
    model.add(rec)
    model.add(tox)
    merged = Structure.Structure("merged")
    merged.add(model)
    return merged, rms_align, extra


def _strip_hetatm_residues(structure: Structure.Structure) -> None:
    """Remove HETATM groups (waters, ligands, ions) from all chains; keep standard ATOM residues only."""
    for model in structure:
        for chain in model:
            het_ids = [res.id for res in chain if res.id[0] != " "]
            for rid in het_ids:
                del chain[rid]


def _clamp_bfactors_for_pdb_columns(structure: Structure.Structure, cap: float = 99.99) -> None:
    """
    BioPython PDBIO can emit malformed occupancy/B-factor columns when B > 99.99 (e.g. ``1.00162.18``
    instead of ``1.00 162.18``), which breaks strict fixed-width parsers (PyRosetta C++).
    Clamping preserves valid PDB column widths.
    """
    for atom in structure.get_atoms():
        b = atom.get_bfactor()
        if b is not None and b > cap:
            atom.set_bfactor(cap)


def _assign_atom_serials_sequential(structure: Structure.Structure) -> None:
    """Assign unique serial numbers 1..N so TER/ATOM lines never reuse the same serial (PDB spec)."""
    serial = 1
    for model in structure:
        for chain in model:
            for res in chain:
                for atom in res:
                    atom.serial_number = serial
                    serial += 1


def write_pdb(
    structure: Structure.Structure,
    out_path: Path,
    *,
    strip_hetatm: bool = True,
    bfactor_cap: float = 99.99,
) -> None:
    """
    Write merged complex for downstream tools (PyRosetta, etc.).

    Default sanitization:
    - Drop HETATM residues (crystal waters/ligands copied with chain A) so the file matches
      ColabFold-style protein-only multimers unless --keep-hetatm is used in CLI.
    - Clamp B-factors so PDB columns stay valid (avoids ``1.00`` + ``162.18`` collapsing).
    - Renumber atom serials sequentially (avoids TER / first-atom-of-next-chain serial clash).
    """
    st = deepcopy(structure)
    if strip_hetatm:
        _strip_hetatm_residues(st)
    _clamp_bfactors_for_pdb_columns(st, cap=bfactor_cap)
    _assign_atom_serials_sequential(st)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    io = PDBIO()
    io.set_structure(st)
    io.save(str(out_path))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toxin-cif", required=True, type=Path, help="Predicted toxin mmCIF (e.g. AF Server model)")
    ap.add_argument(
        "--native",
        type=Path,
        default=None,
        help="Native 6A95 mmCIF/PDB (default: download to --cache-dir/6A95.cif)",
    )
    ap.add_argument("--cache-dir", type=Path, default=Path(".cache_structures"))
    ap.add_argument("--native-rec-chain", default="A")
    ap.add_argument("--native-tox-chain", default="B", help="Native toxin chain in 6A95 (B)")
    ap.add_argument("--toxin-chain", default="A", help="Chain ID of toxin in the prediction (usually A)")
    ap.add_argument("--out-rec-chain", default="A")
    ap.add_argument("--out-tox-chain", default="B")
    ap.add_argument("-o", "--output", required=True, type=Path, help="Merged complex PDB output")
    ap.add_argument("--metrics-out", type=Path, help="Write JSON with AF + docking metrics")
    ap.add_argument(
        "--af-result-dir",
        type=Path,
        help="Folder with summary_confidences_*.json (default: parent of --toxin-cif)",
    )
    ap.add_argument("--contact-cutoff", type=float, default=8.0, help="CA–CA cutoff for pseudo-DockQ contacts")
    ap.add_argument(
        "--strict-positional",
        action="store_true",
        help="Superpose 1:1 by chain order (requires identical CA counts). Default: same residue number/icode on both chains.",
    )
    ap.add_argument(
        "--keep-hetatm",
        action="store_true",
        help="Keep HETATM residues (waters, ligands) copied from native chain A. Default: strip them for "
        "protein-only PDBs closer to ColabFold multimers and friendlier to PyRosetta.",
    )
    ap.add_argument(
        "--bfactor-cap",
        type=float,
        default=99.99,
        metavar="FLOAT",
        help="Cap B-factors before writing PDB (default 99.99) so occupancy/tempFactor columns stay valid for strict parsers.",
    )
    args = ap.parse_args()

    native_path = args.native
    if native_path is None:
        native_path = args.cache_dir / "6A95.cif"
        if not native_path.is_file():
            print(f"Downloading 6A95 -> {native_path}", file=sys.stderr)
            download_6a95_cif(native_path)

    if not args.toxin_cif.is_file():
        print(f"ERROR: toxin CIF not found: {args.toxin_cif}", file=sys.stderr)
        return 1
    if not native_path.is_file():
        print(f"ERROR: native not found: {native_path}", file=sys.stderr)
        return 1

    merged, rms_align, sp_extra = merge_aligned_toxin(
        native_path,
        args.toxin_cif,
        native_rec_chain=args.native_rec_chain,
        native_tox_chain=args.native_tox_chain,
        toxin_chain=args.toxin_chain,
        out_rec_chain=args.out_rec_chain,
        out_tox_chain=args.out_tox_chain,
        strict_positional=args.strict_positional,
    )

    write_pdb(
        merged,
        args.output,
        strip_hetatm=not args.keep_hetatm,
        bfactor_cap=args.bfactor_cap,
    )
    print(f"Wrote merged complex: {args.output}", file=sys.stderr)

    metrics: dict = {
        "native_reference": str(native_path.resolve()),
        "toxin_prediction": str(args.toxin_cif.resolve()),
        "merged_output": str(args.output.resolve()),
        "toxin_ca_rmsd_vs_native_chain_B_after_align": rms_align,
        "note": "Single-chain AF Server: pTM describes monomer confidence; true ipTM for "
        "your toxin@receptor is not defined until you score the merged complex (e.g. AF3 multimer or PyRosetta).",
    }
    metrics.update(sp_extra)

    conf = _infer_confidence_json(args.toxin_cif)
    if conf is None or not conf.is_file():
        m = re.search(r"model_(\d+)", args.toxin_cif.name, re.I)
        idx = m.group(1) if m else "1"
        base = args.af_result_dir if args.af_result_dir else args.toxin_cif.parent
        conf = base / f"{base.name}_summary_confidences_{idx}.json"
    if conf.is_file():
        try:
            metrics["alphafold_server_summary_confidences"] = json.loads(conf.read_text())
            metrics["alphafold_server_summary_path"] = str(conf.resolve())
        except Exception as e:
            metrics["alphafold_server_summary_error"] = str(e)
    else:
        metrics["alphafold_server_summary_path"] = None

    mnum = re.search(r"model_(\d+)", args.toxin_cif.name, re.I)
    if mnum:
        fd = args.toxin_cif.parent / f"{args.toxin_cif.parent.name}_full_data_{mnum.group(1)}.json"
        if fd.is_file():
            try:
                raw = json.loads(fd.read_text())
                pae = raw.get("pae")
                if isinstance(pae, list) and pae:
                    arr = np.array(pae, dtype=float)
                    metrics["alphafold_server_pae_mean"] = float(arr.mean())
                    metrics["alphafold_server_pae_min"] = float(arr.min())
                    metrics["alphafold_server_pae_max"] = float(arr.max())
                apl = raw.get("atom_plddts")
                if isinstance(apl, list) and apl:
                    metrics["alphafold_server_atom_plddt_mean"] = float(np.mean(apl))
                metrics["alphafold_server_full_data_path"] = str(fd.resolve())
            except Exception as e:
                metrics["alphafold_server_full_data_error"] = str(e)

    dock = pseudo_dockq_after_receptor_superpose(
        native_path,
        args.output,
        rec_chain=args.out_rec_chain,
        bind_chain=args.out_tox_chain,
        contact_cutoff_A=args.contact_cutoff,
    )
    metrics.update(dock)

    if args.metrics_out:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2))
        print(f"Wrote metrics: {args.metrics_out}", file=sys.stderr)

    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
