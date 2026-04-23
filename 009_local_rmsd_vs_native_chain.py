#!/usr/bin/env python3
"""
Superpose a predicted chain onto the same chain in a native PDB and report CA RMSD.

Typical use (ColabFold outputs for MPNN multimers vs 6A95 chain B):
  python scripts/rmsd_vs_native_chain.py \\
    --native 6A95.pdb --ref-chain B \\
    --predict-dir ./predicted_pdbs --mobile-chain B \\
    -o rmsd_chain_b.csv

Requires: biopython (pandas optional for pretty terminal table).
"""

from __future__ import annotations

# Printed by colab_rmsd_mpnn_predictions.ipynb after load — bump when you change logic.
RMSD_SCRIPT_BUILD_ID = "2026-04-02.3"

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore

from Bio.PDB import PDBParser, Superimposer
from Bio.PDB.Polypeptide import is_aa

try:
    from Bio.PDB.Polypeptide import three_to_one as _resname_to_one_letter
except ImportError:
    # Biopython ≥1.82 removed three_to_one from Polypeptide
    from Bio.SeqUtils import seq1

    def _resname_to_one_letter(resname: str) -> str:
        return seq1(resname)


def chain_ca_lengths(structure) -> Dict[str, int]:
    """Per-chain standard CA counts (model 0)."""
    model = structure[0]
    out: Dict[str, int] = {}
    for chain in model:
        cid = chain.id
        n = 0
        for res in chain:
            if res.id[0] != " ":
                continue
            if not is_aa(res, standard=True):
                continue
            if "CA" in res:
                n += 1
        if n > 0:
            out[cid] = n
    return out


def resolve_mobile_chain_id(
    mob_structure,
    preferred: str,
) -> Tuple[str, str]:
    """
    Pick which chain in the prediction corresponds to the toxin / mobile chain.

    If ``preferred`` exists and has CA atoms, use it. Otherwise:
    - single chain in PDB → use it (typical single-chain ColabFold);
    - multiple chains → use the **shortest** (heuristic: toxin vs large channel on 6A95-like complexes).

    Returns (chain_id, note) where note is empty if no fallback was needed.
    """
    lengths = chain_ca_lengths(mob_structure)
    if not lengths:
        raise ValueError("No standard residues with CA in prediction structure")

    if preferred in lengths:
        return preferred, ""

    ids = sorted(lengths.keys())
    if len(ids) == 1:
        cid = ids[0]
        return cid, f"chain {preferred!r} missing; using only chain {cid!r}"

    # Multiple chains: shortest ≈ toxin when paired with a large channel
    shortest = min(lengths, key=lambda c: (lengths[c], c))
    return (
        shortest,
        f"chain {preferred!r} missing; using shortest chain {shortest!r} ({lengths[shortest]} CA)",
    )


def _chain_ca_atoms_and_keys(structure, chain_id: str) -> Tuple[List, List[Tuple]]:
    """CA Atom objects and residue ids for standard residues in chain order."""
    model = structure[0]
    if chain_id not in model:
        raise ValueError(f"Chain {chain_id!r} not found in structure")
    chain = model[chain_id]
    atoms = []
    res_keys: List[Tuple] = []
    for res in chain:
        if res.id[0] != " ":
            continue
        if not is_aa(res, standard=True):
            continue
        if "CA" not in res:
            continue
        atoms.append(res["CA"])
        res_keys.append(res.id)
    if not atoms:
        raise ValueError(f"No CA atoms in chain {chain_id!r}")
    return atoms, res_keys


def ca_rmsd_after_superposition(
    ref_structure,
    mob_structure,
    ref_chain: str,
    mob_chain: str,
    *,
    match_by_residue_id: bool = False,
) -> Tuple[float, int]:
    """
    Superpose mobile CA onto reference CA; return (rmsd, n_atoms).

    If lengths differ and match_by_residue_id is True, pairs residues with the same
    (hetero, seq, icode) present in both chains.
    """
    ref_atoms, ref_keys = _chain_ca_atoms_and_keys(ref_structure, ref_chain)
    mob_atoms, mob_keys = _chain_ca_atoms_and_keys(mob_structure, mob_chain)

    if len(ref_atoms) == len(mob_atoms) and not match_by_residue_id:
        r_list, m_list = ref_atoms, mob_atoms
    elif match_by_residue_id:
        mob_map = {k: a for k, a in zip(mob_keys, mob_atoms)}
        r_list = []
        m_list = []
        for k, ra in zip(ref_keys, ref_atoms):
            if k in mob_map:
                r_list.append(ra)
                m_list.append(mob_map[k])
        if len(r_list) < 3:
            raise ValueError(
                f"Too few matched residues by id: {len(r_list)} (need >= 3)"
            )
    else:
        raise ValueError(
            f"CA count mismatch: ref chain {ref_chain} has {len(ref_atoms)}, "
            f"mobile chain {mob_chain} has {len(mob_atoms)}. "
            "Use --match-by-residue-id if numbering aligns, or fix models."
        )

    sup = Superimposer()
    sup.set_atoms(r_list, m_list)
    return float(sup.rms), len(r_list)


def _sequence_from_chain(structure, chain_id: str) -> str:
    """One-letter sequence for standard residues in chain order."""
    model = structure[0]
    chain = model[chain_id]
    out = []
    for res in chain:
        if res.id[0] != " ":
            continue
        if not is_aa(res, standard=True):
            continue
        try:
            out.append(_resname_to_one_letter(res.get_resname()))
        except Exception:
            out.append("X")
    return "".join(out)


def pick_representative_pdb(job_dir: Path) -> Optional[Path]:
    """
    Choose one ColabFold-style model PDB per job folder.
    Prefer rank 001 unrelaxed; else first unrelaxed; else first .pdb.
    """
    pdbs = sorted(job_dir.glob("*.pdb"))
    if not pdbs:
        pdbs = sorted(job_dir.rglob("*.pdb"))
    if not pdbs:
        return None

    def score(p: Path) -> Tuple[int, str]:
        name = p.name.lower()
        # lower tuple sorts first for better models
        rank_penalty = 0
        if "rank_001" in name or "rank001" in name:
            rank_penalty = 0
        elif re.search(r"rank_(\d+)", name):
            m = re.search(r"rank_(\d+)", name)
            if m:
                rank_penalty = int(m.group(1))
        unrelaxed = 0 if "unrelaxed" in name else 1
        return (unrelaxed, rank_penalty, name)

    ranked = sorted(pdbs, key=score)
    return ranked[0]


def iter_prediction_jobs(
    predict_root: Path,
    *,
    one_pdb_per_subdir: bool = True,
) -> List[Path]:
    """
    If one_pdb_per_subdir: each immediate subdirectory that contains PDBs yields
    one representative path. If False: all *.pdb under predict_root recursively.
    """
    if not predict_root.is_dir():
        raise FileNotFoundError(f"Not a directory: {predict_root}")

    if not one_pdb_per_subdir:
        return sorted(predict_root.rglob("*.pdb"))

    out: List[Path] = []
    for sub in sorted(predict_root.iterdir()):
        if not sub.is_dir():
            continue
        p = pick_representative_pdb(sub)
        if p is not None:
            out.append(p)
    if not out:
        # flat layout: PDBs directly under root
        for p in sorted(predict_root.glob("*.pdb")):
            out.append(p)
    return out


def native_fingerprint(native_path: Path, nbytes: int = 1_000_000) -> str:
    """Short hash of native PDB (full file if smaller than nbytes, else prefix+size)."""
    data = native_path.read_bytes()
    if len(data) <= nbytes:
        h = hashlib.sha256(data).hexdigest()
    else:
        h = hashlib.sha256(data[:nbytes] + str(len(data)).encode()).hexdigest()
    return h[:16]


def prediction_stat_fingerprint(pred_path: Path) -> Dict[str, Any]:
    st = pred_path.stat()
    return {"mtime_ns": st.st_mtime_ns, "size": st.st_size}


def rmsd_settings_key(
    ref_chain: str,
    mob_chain: str,
    match_by_residue_id: bool,
) -> Dict[str, Any]:
    return {
        "ref_chain": ref_chain,
        "mobile_chain": mob_chain,
        "match_by_residue_id": bool(match_by_residue_id),
    }


def load_rmsd_manifest(manifest_path: Path) -> Dict[str, Any]:
    if not manifest_path.is_file():
        return {"version": 1, "native_fp": "", "settings": {}, "files": {}}
    try:
        data = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        return {"version": 1, "native_fp": "", "settings": {}, "files": {}}
    data.setdefault("version", 1)
    data.setdefault("native_fp", "")
    data.setdefault("settings", {})
    data.setdefault("files", {})
    return data


def save_rmsd_manifest(manifest_path: Path, manifest: Dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def filter_preds_already_processed(
    preds: Sequence[Path],
    result_root: Path,
    native_path: Path,
    ref_chain: str,
    mob_chain: str,
    match_by_residue_id: bool,
    manifest: Dict[str, Any],
) -> Tuple[List[Path], List[Path], bool]:
    """
    Return (to_process, skipped, invalidate_file_entries).

    If native PDB fingerprint or RMSD settings changed, invalidate_file_entries is True
    and every prediction is reprocessed; the manifest ``files`` map should be replaced
    (not merged) after a successful run.
    """
    result_root = result_root.resolve()
    native_path = native_path.resolve()
    cur_native = native_fingerprint(native_path)
    cur_settings = rmsd_settings_key(ref_chain, mob_chain, match_by_residue_id)

    if manifest.get("native_fp") != cur_native or manifest.get("settings") != cur_settings:
        return list(preds), [], True

    files: Dict[str, Any] = manifest.get("files") or {}
    to_process: List[Path] = []
    skipped: List[Path] = []

    for p in preds:
        p = p.resolve()
        try:
            rel = p.relative_to(result_root).as_posix()
        except ValueError:
            rel = str(p)
        rec = files.get(rel)
        if not rec:
            to_process.append(p)
            continue
        try:
            fp = prediction_stat_fingerprint(p)
        except OSError:
            to_process.append(p)
            continue
        if rec.get("mtime_ns") == fp["mtime_ns"] and rec.get("size") == fp["size"]:
            skipped.append(p)
        else:
            to_process.append(p)

    return to_process, skipped, False


def update_rmsd_manifest_after_run(
    manifest: Dict[str, Any],
    result_root: Path,
    native_path: Path,
    ref_chain: str,
    mob_chain: str,
    match_by_residue_id: bool,
    processed_paths: Sequence[Path],
    *,
    replace_all_files: bool,
) -> Dict[str, Any]:
    result_root = result_root.resolve()
    manifest["native_fp"] = native_fingerprint(native_path)
    manifest["settings"] = rmsd_settings_key(ref_chain, mob_chain, match_by_residue_id)
    new_files: Dict[str, Any] = {}
    skipped_unreadable: List[str] = []
    for p in processed_paths:
        p = p.resolve()
        try:
            rel = p.relative_to(result_root).as_posix()
        except ValueError:
            rel = str(p)
        try:
            new_files[rel] = prediction_stat_fingerprint(p)
        except OSError:
            # Drive sync / rename / delete between scan and manifest write; mirror
            # filter_preds_already_processed which treats missing files as changed.
            skipped_unreadable.append(rel)
            continue
    if skipped_unreadable:
        print(
            f"[rmsd] manifest: skipped {len(skipped_unreadable)} path(s) "
            "not stat-able (missing or I/O error); re-run to retry.",
            file=sys.stderr,
        )
        for rel in skipped_unreadable[:25]:
            print(f"  [skipped] {rel}", file=sys.stderr)
        if len(skipped_unreadable) > 25:
            print(
                f"  ... and {len(skipped_unreadable) - 25} more",
                file=sys.stderr,
            )
        sys.stderr.flush()
    if replace_all_files:
        manifest["files"] = new_files
    else:
        manifest.setdefault("files", {})
        manifest["files"].update(new_files)
    return manifest


def apply_rmsd_flags(
    rows: Sequence[dict],
    ref_chain: str,
    rmsd_flag_aa: Optional[float],
) -> List[dict]:
    """
    Add columns for downstream filtering: ``ref_chain``, ``mobile_matches_ref_chain``,
    ``rmsd_above_threshold_aa``.

    When ColabFold outputs only chain A, ``mobile_matches_ref_chain`` is False even if
    RMSD vs native B is meaningful—do not pool blindly with rows where mobile is B.

    ``rmsd_flag_aa``: if None or negative, ``rmsd_above_threshold_aa`` is always False.
    """
    ref = str(ref_chain).strip()
    out: List[dict] = []
    thr = rmsd_flag_aa if (rmsd_flag_aa is not None and rmsd_flag_aa >= 0) else None
    for r in rows:
        d = dict(r)
        mob = str(d.get("mobile_chain_used") or "").strip()
        d["ref_chain"] = ref
        d["mobile_matches_ref_chain"] = bool(mob and mob == ref)
        err = str(d.get("error") or "").strip()
        raw = d.get("ca_rmsd")
        try:
            if raw is None or raw == "":
                rmsd_f = float("nan")
            else:
                rmsd_f = float(raw)
        except (TypeError, ValueError):
            rmsd_f = float("nan")
        if thr is None:
            d["rmsd_above_threshold_aa"] = False
        else:
            d["rmsd_above_threshold_aa"] = (
                not err and math.isfinite(rmsd_f) and rmsd_f > thr
            )
        out.append(d)
    return out


def merge_csv_rows(
    existing_csv: Optional[Path],
    new_rows: Sequence[dict],
    replaced_pdb_paths: Sequence[str],
) -> List[dict]:
    """Drop rows whose pdb_path is in replaced_pdb_paths, append new_rows."""
    import csv as csv_mod

    kept: List[dict] = []
    replaced = set(replaced_pdb_paths)
    if existing_csv and existing_csv.is_file():
        with existing_csv.open(newline="") as f:
            reader = csv_mod.DictReader(f)
            fieldnames = reader.fieldnames
            for row in reader:
                pp = row.get("pdb_path", "")
                if pp in replaced:
                    continue
                kept.append(dict(row))
    kept.extend(list(new_rows))
    return kept


def batch_rmsd(
    native_path: Path,
    prediction_paths: Sequence[Path],
    ref_chain: str,
    mob_chain: str,
    *,
    match_by_residue_id: bool = False,
) -> List[dict]:
    parser = PDBParser(QUIET=True)
    ref = parser.get_structure("ref", str(native_path))
    mobile_auto = mob_chain.strip().lower() == "auto"
    preferred = "B"

    rows = []
    for pred_path in prediction_paths:
        row = {
            "pdb_path": str(pred_path),
            "design_folder": pred_path.parent.name,
            "basename": pred_path.name,
        }
        try:
            mob = parser.get_structure("mob", str(pred_path))
            if mobile_auto:
                mob_use, note = resolve_mobile_chain_id(mob, preferred)
            else:
                mob_use = mob_chain.strip()
                note = ""
            row["mobile_chain_used"] = mob_use
            row["chain_resolution_note"] = note
            rmsd, n = ca_rmsd_after_superposition(
                ref,
                mob,
                ref_chain,
                mob_use,
                match_by_residue_id=match_by_residue_id,
            )
            seq = _sequence_from_chain(mob, mob_use)
            row["ca_rmsd"] = rmsd
            row["n_ca_aligned"] = n
            row["mobile_chain_sequence_sha256"] = hashlib.sha256(
                seq.encode()
            ).hexdigest()[:16]
            row["seq_len"] = len(seq)
            row["error"] = ""
        except Exception as e:
            row["mobile_chain_used"] = ""
            row["chain_resolution_note"] = ""
            row["ca_rmsd"] = float("nan")
            row["n_ca_aligned"] = 0
            row["mobile_chain_sequence_sha256"] = ""
            row["seq_len"] = 0
            row["error"] = str(e)
        rows.append(row)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--native",
        required=True,
        type=Path,
        help="Reference PDB (e.g. 6A95 from RCSB)",
    )
    ap.add_argument(
        "--ref-chain",
        default="B",
        help="Chain ID in the native structure (default: B)",
    )
    ap.add_argument(
        "--predict-dir",
        required=True,
        type=Path,
        help="Folder of predicted PDBs or ColabFold job subfolders",
    )
    ap.add_argument(
        "--mobile-chain",
        default="auto",
        help="Chain in prediction: A, B, ... or 'auto' (prefer B; else only chain, else shortest)",
    )
    ap.add_argument(
        "-o",
        "--output-csv",
        type=Path,
        default=None,
        help="Write results table to this CSV path",
    )
    ap.add_argument(
        "--flat-pdbs",
        action="store_true",
        help="Use every *.pdb under --predict-dir recursively (no per-subfolder pick)",
    )
    ap.add_argument(
        "--match-by-residue-id",
        action="store_true",
        help="Pair CA atoms by residue number when lengths differ",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="JSON manifest for incremental runs (default: .rmsd_sync_manifest.json next to -o, or predict-dir)",
    )
    ap.add_argument(
        "--force-reprocess",
        action="store_true",
        help="Ignore manifest and score every prediction PDB again",
    )
    ap.add_argument(
        "--rmsd-flag-aa",
        type=float,
        default=10.0,
        metavar="ANGSTROM",
        help=(
            "Set rmsd_above_threshold_aa when CA RMSD exceeds this (default: 10). "
            "Use a negative value to disable that flag."
        ),
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    preds: Iterable[Path]
    if args.flat_pdbs:
        preds = sorted(args.predict_dir.rglob("*.pdb"))
    else:
        preds = iter_prediction_jobs(args.predict_dir, one_pdb_per_subdir=True)

    preds = list(preds)
    if not preds:
        print("No PDB files found.", file=sys.stderr)
        return 1

    manifest_path = args.manifest
    if manifest_path is None:
        if args.output_csv:
            manifest_path = args.output_csv.parent / ".rmsd_sync_manifest.json"
        else:
            manifest_path = args.predict_dir / ".rmsd_sync_manifest.json"

    manifest = load_rmsd_manifest(manifest_path)
    if args.force_reprocess:
        to_process = preds
        skipped: List[Path] = []
        replace_all = True
    else:
        to_process, skipped, invalidate = filter_preds_already_processed(
            preds,
            args.predict_dir,
            args.native,
            args.ref_chain,
            args.mobile_chain,
            args.match_by_residue_id,
            manifest,
        )
        replace_all = invalidate
    print(
        f"[RMSD sync] total={len(preds)} to_process={len(to_process)} skipped={len(skipped)} manifest={manifest_path}",
        file=sys.stderr,
    )

    new_rows: List[dict] = []
    if to_process:
        new_rows = batch_rmsd(
            args.native,
            to_process,
            args.ref_chain,
            args.mobile_chain,
            match_by_residue_id=args.match_by_residue_id,
        )
        manifest = update_rmsd_manifest_after_run(
            manifest,
            args.predict_dir,
            args.native,
            args.ref_chain,
            args.mobile_chain,
            args.match_by_residue_id,
            to_process,
            replace_all_files=replace_all,
        )
        save_rmsd_manifest(manifest_path, manifest)

    rows: List[dict]
    if args.output_csv:
        replaced = [str(p) for p in to_process]
        rows = merge_csv_rows(args.output_csv, new_rows, replaced)
        flag_thr: Optional[float] = (
            None if args.rmsd_flag_aa < 0 else float(args.rmsd_flag_aa)
        )
        rows = apply_rmsd_flags(rows, args.ref_chain, flag_thr)
        fieldnames = [
            "design_folder",
            "basename",
            "mobile_chain_used",
            "chain_resolution_note",
            "ref_chain",
            "mobile_matches_ref_chain",
            "rmsd_above_threshold_aa",
            "ca_rmsd",
            "n_ca_aligned",
            "seq_len",
            "mobile_chain_sequence_sha256",
            "error",
            "pdb_path",
        ]
        with args.output_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                out = {k: r.get(k, "") for k in fieldnames}
                w.writerow(out)
        print(f"Wrote {args.output_csv} ({len(rows)} rows).")
    else:
        flag_thr = None if args.rmsd_flag_aa < 0 else float(args.rmsd_flag_aa)
        rows = apply_rmsd_flags(new_rows, args.ref_chain, flag_thr)

    if pd is not None:
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        for r in rows:
            print(r)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
