#!/usr/bin/env python3
"""
compute_binding_energy.py  —  v2.1

Computes interface metrics for a protein–protein complex PDB using PyRosetta.

Previous version used InterfaceAnalyzerMover.get_interface_dG() which had two
problems: (1) the getter method names do not exist in all PyRosetta builds,
causing silent fallback to a wrong value; (2) the fallback value returned was
the total complex REU score, not the interface delta, giving numbers in the
thousands for unrelaxed AlphaFold models.

This version uses a reliable split-score approach:

    interface_dG = score(AB_complex) - score(A_alone) - score(B_alone)

after a brief sidechain-only minimisation to remove the steric clashes that
are always present in unrelaxed AlphaFold2 / AF3 models.  Backbone atoms are
never moved, so the predicted fold is preserved.

Metrics written
---------------
  pyrosetta_binding_dG              interface DeltaG in REU (negative = favourable)
  bsa                               buried surface area in Ang^2 (SasaCalc, probe 1.4 Ang)
  n_contacts                        residue pairs with Cbeta < 8 Ang across interface
  pyrosetta_interface_hbonds        cross-interface H-bond count (HBondSet)
  pyrosetta_interface_sc            shape complementarity 0-1 (ShapeComplementarityFilter)
  pyrosetta_interface_packstat      NaN in this version (IAM not used)
  pyrosetta_interface_hydrophobicity_kd_mean  mean Kyte-Doolittle at interface residues
  fa_total_score                    total REU of complex after minimisation
  pyrosetta_status                  ok | error:... | sequence_mismatch
  interface_delta                   alias for pyrosetta_binding_dG (backward compat)
  total_score                       alias for fa_total_score (backward compat)
  expected_mpnn_sequence            from --expected-sequence or batch CSV column
  observed_chain_sequence           one-letter sequence read from sequence-chain
  sequence_chain_checked            chain letter used for sequence check

Usage
-----
  Single PDB:
    python compute_binding_energy.py complex.pdb [-o out.csv]
    python compute_binding_energy.py complex.pdb --chain-a A --chain-b B -o out.csv
    python compute_binding_energy.py complex.pdb --no-minimize -o out.csv

  Batch from CSV / TSV  (AF3 merged PDBs or any manifest):
    python compute_binding_energy.py --batch-csv manifest.csv \\
           [--pdb-col merged_pdb_path] [--design-col design_id] \\
           [--sequence-col MPNN_sequence] [--sequence-chain B] -o out.csv

  Legacy batch-dir mode (backward compat with run_binding_energy_array.sh):
    python compute_binding_energy.py --batch-dir outputs/ \\
           [--interface A_B] [--model-file model_5.crderr.pdb] -o out.csv

Environment
-----------
  PYROSETTA_EXTRA_INIT   extra flags appended to pyrosetta.init()
  PYROSETTA_FAULTHANDLER set to 0 to disable faulthandler
  SKIP_SEQUENCE_VALIDATION  set to 1 to ignore --expected-sequence checks
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enable faulthandler so SIGSEGV from PyRosetta produces a traceback
if os.environ.get("PYROSETTA_FAULTHANDLER", "1") == "1":
    import faulthandler
    faulthandler.enable(all_threads=True)


# ---------------------------------------------------------------------------
# Kyte-Doolittle hydrophobicity table
# ---------------------------------------------------------------------------
_KD: Dict[str, float] = {
    "A":  1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C":  2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I":  4.5,
    "L":  3.8, "K": -3.9, "M":  1.9, "F":  2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V":  4.2,
}


# ---------------------------------------------------------------------------
# Output columns — must match merge_binding_energy_csv.py fieldnames
# (bsa and n_contacts are extras; merge script uses extrasaction="ignore")
# ---------------------------------------------------------------------------
FIELDNAMES = [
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


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _init_flags() -> str:
    base = "-mute all -ignore_unrecognized_res -ignore_waters"
    extra = (os.environ.get("PYROSETTA_EXTRA_INIT") or "").strip()
    return f"{base} {extra}" if extra else base


def _norm_seq(s: str) -> str:
    """Collapse whitespace and upper-case a sequence string."""
    return "".join(s.split()).upper()


def _nan_row(
    design: str,
    status: str,
    expected_seq: str = "",
    seq_chain: str = "B",
    obs_seq: str = "",
) -> Dict[str, Any]:
    nan = float("nan")
    return {
        "design": design,
        "pyrosetta_binding_dG": nan,
        "pyrosetta_interface_hbonds": nan,
        "pyrosetta_interface_unsat": nan,
        "pyrosetta_interface_sc": nan,
        "pyrosetta_interface_packstat": nan,
        "pyrosetta_interface_hydrophobicity_kd_mean": nan,
        "pyrosetta_status": status,
        "fa_total_score": nan,
        "bsa": nan,
        "n_contacts": nan,
        "interface_delta": nan,
        "total_score": nan,
        "expected_mpnn_sequence": expected_seq.strip(),
        "observed_chain_sequence": obs_seq,
        "sequence_chain_checked": seq_chain,
    }


# ---------------------------------------------------------------------------
# PDB pre-processing
# ---------------------------------------------------------------------------

# Standard 3-letter codes for the 20 canonical amino acids
_STD_AA = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY",
    "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL",
})


def _prepare_pdb_for_rosetta(pdb_path: Path) -> Path:
    """
    Combined PDB pre-processing that fixes two known issues before handing
    the file to PyRosetta:

    1. MODEL / ENDMDL records (ColabFold multimer format): extracts only the
       first MODEL block so PyRosetta does not see duplicate chains.

    2. HETATM records from crystal structures (glycans such as NAG,
       lipids, ions): PyRosetta's carbohydrate module recognises NAG and
       loads it into the pose, which corrupts chain A protein loading when
       the 6A95 crystal structure is used as the receptor.  Stripping all
       HETATM records and waters (HOH) before loading is standard practice
       for interface analysis and does not affect binding-energy metrics.

    Returns the original path unchanged if no modification is needed;
    otherwise writes a temp file and returns its path (caller must delete it).
    """
    text = pdb_path.read_text(errors="replace")
    lines = text.splitlines(keepends=True)

    # --- Step 1: extract first MODEL block if MODEL records are present -----
    if any(l.startswith("MODEL ") for l in lines):
        pre: List[str] = []
        body: List[str] = []
        in_first = False
        for line in lines:
            if line.startswith("MODEL ") and not in_first:
                in_first = True
                continue
            if line.startswith("ENDMDL") and in_first:
                break
            if not in_first:
                pre.append(line)
            else:
                body.append(line)
        lines = pre + body

    # --- Step 2: keep only standard-residue ATOM records --------------------
    # Drop: HETATM (glycans, lipids, ions), HOH waters, MODEL/ENDMDL headers.
    # Rebuild TER records after the last ATOM of each chain; add END at close.
    out: List[str] = []
    current_chain: Optional[str] = None
    last_atom_line: Optional[str] = None

    for line in lines:
        rec = line[:6].rstrip()
        if rec == "ATOM":
            resname = line[17:20].strip()
            if resname == "HOH":
                continue  # skip crystallographic waters
            chain = line[21] if len(line) > 21 else " "
            if chain != current_chain:
                if current_chain is not None and last_atom_line is not None:
                    # Insert TER after the previous chain's last ATOM
                    out.append("TER\n")
                current_chain = chain
            out.append(line)
            last_atom_line = line
        # HETATM, REMARK, HEADER, SEQRES, etc. → silently dropped

    if current_chain is not None:
        out.append("TER\n")
    out.append("END\n")

    # Check if we actually changed anything
    original_atom_lines = [l for l in text.splitlines(keepends=True) if l.startswith("ATOM")]
    if len(out) - 2 == len(original_atom_lines) and "MODEL " not in text:
        return pdb_path  # no change needed, avoid temp file

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".pdb", delete=False, prefix="cbe_clean_"
    )
    tmp.writelines(out)
    tmp.close()
    return Path(tmp.name)


# Keep old name as alias so any external code that imports it still works
def _extract_first_model(pdb_path: Path) -> Path:
    return _prepare_pdb_for_rosetta(pdb_path)


# ---------------------------------------------------------------------------
# Chain handling
# ---------------------------------------------------------------------------

def _split_pose_by_chain(pose) -> List[Tuple[str, Any]]:
    """
    Return a list of (chain_id, sub_pose) tuples, one per chain.
    Works regardless of residue numbering (AF3 merged PDBs start at residue 47).
    Empty chains are skipped.
    """
    chains_vec = pose.split_by_chain()
    result: List[Tuple[str, Any]] = []
    for i in range(1, len(chains_vec) + 1):
        cp = chains_vec[i]
        if cp.total_residue() == 0:
            continue
        # Retrieve the chain letter from pdb_info of the first residue
        if cp.pdb_info() and cp.pdb_info().chain(1):
            cid = cp.pdb_info().chain(1)
        else:
            cid = str(i)  # fallback
        result.append((cid, cp))
    return result


def _auto_detect_chains(chain_poses: List[Tuple[str, Any]]) -> Tuple[str, str]:
    """
    Identify receptor (longest chain) and binder (shortest chain) automatically.
    For NavPaS (~1300 aa) + mini-protein (~57 aa) this is unambiguous.
    Returns (receptor_chain_id, binder_chain_id).
    """
    if len(chain_poses) < 2:
        raise ValueError(
            f"Complex must have at least 2 chains; found {len(chain_poses)}: "
            + ", ".join(f"{cid}({cp.total_residue()})" for cid, cp in chain_poses)
        )
    by_len = sorted(chain_poses, key=lambda t: t[1].total_residue())
    return by_len[-1][0], by_len[0][0]  # receptor, binder


def _sequence_from_chain(pose, chain_id: str) -> str:
    """One-letter amino acid sequence for all residues on the given chain."""
    return "".join(
        pose.residue(i).name1()
        for i in range(1, pose.total_residue() + 1)
        if pose.pdb_info().chain(i) == chain_id
    )


# ---------------------------------------------------------------------------
# Minimisation
# ---------------------------------------------------------------------------

def _minimize_sidechains(pose, sfxn) -> None:
    """
    Sidechain-only gradient minimisation (chi angles; backbone and jumps frozen).
    Removes clashing sidechains from unrelaxed AlphaFold models without altering
    the predicted backbone fold.  Typically takes 5-30 s for a ~1400-residue complex.
    """
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.protocols.minimization_packing import MinMover

    mm = MoveMap()
    mm.set_bb(False)    # backbone locked
    mm.set_chi(True)    # sidechains free
    mm.set_jump(False)  # rigid-body DOFs locked

    mover = MinMover()
    mover.movemap(mm)
    mover.score_function(sfxn)
    mover.tolerance(0.01)
    mover.min_type("lbfgs_armijo_nonmonotone")
    mover.apply(pose)   # modifies pose in-place


# ---------------------------------------------------------------------------
# Metric computations
# ---------------------------------------------------------------------------

def _score(pose, sfxn) -> float:
    return float(sfxn(pose))


def _compute_bsa(complex_pose, chain_a_pose, chain_b_pose) -> float:
    """
    Buried surface area = SASA(A_alone) + SASA(B_alone) - SASA(AB_complex)
    Uses a probe radius of 1.4 Ang (water molecule).
    Tries two PyRosetta API styles for portability across versions.
    """
    try:
        from pyrosetta.rosetta.core.scoring.sasa import calc_total_sasa
        sasa_ab = calc_total_sasa(complex_pose, 1.4)
        sasa_a  = calc_total_sasa(chain_a_pose,  1.4)
        sasa_b  = calc_total_sasa(chain_b_pose,  1.4)
        return float(sasa_a + sasa_b - sasa_ab)
    except Exception:
        pass
    try:
        from pyrosetta.rosetta.core.scoring.sasa import SasaCalc
        calc = SasaCalc()
        calc.calculate(complex_pose);  sasa_ab = float(calc.get_total_sasa())
        calc.calculate(chain_a_pose);  sasa_a  = float(calc.get_total_sasa())
        calc.calculate(chain_b_pose);  sasa_b  = float(calc.get_total_sasa())
        return sasa_a + sasa_b - sasa_ab
    except Exception:
        return float("nan")


def _count_contacts(pose, chain_a_id: str, chain_b_id: str, cutoff: float = 8.0) -> int:
    """
    Count residue pairs (one from each chain) whose Cbeta atoms are within
    cutoff Angstroms.  Glycine uses Calpha instead of Cbeta.
    """
    from pyrosetta.rosetta.core.id import AtomID

    cutoff2 = cutoff * cutoff

    def _cb_xyz(pos):
        res = pose.residue(pos)
        atom = "CA" if res.name1() == "G" else "CB"
        try:
            return pose.xyz(AtomID(res.atom_index(atom), pos))
        except Exception:
            return None

    pos_a = [i for i in range(1, pose.total_residue() + 1)
             if pose.pdb_info().chain(i) == chain_a_id]
    pos_b = [i for i in range(1, pose.total_residue() + 1)
             if pose.pdb_info().chain(i) == chain_b_id]

    # Pre-compute binder/receptor Cbeta positions for efficiency
    xyz_b = [(ib, _cb_xyz(ib)) for ib in pos_b]
    xyz_b = [(ib, xb) for ib, xb in xyz_b if xb is not None]

    n = 0
    for ia in pos_a:
        xa = _cb_xyz(ia)
        if xa is None:
            continue
        for _ib, xb in xyz_b:
            dx = xa.x - xb.x
            dy = xa.y - xb.y
            dz = xa.z - xb.z
            if dx * dx + dy * dy + dz * dz <= cutoff2:
                n += 1
    return n


def _count_hbonds(pose, chain_a_id: str, chain_b_id: str) -> float:
    """
    Count hydrogen bonds that cross the A-B interface using PyRosetta's HBondSet.
    Returns NaN if the HBondSet API is unavailable.
    """
    try:
        from pyrosetta.rosetta.core.scoring.hbonds import HBondSet, fill_hbond_set

        hbset = HBondSet()
        fill_hbond_set(pose, False, hbset)

        res_a = frozenset(
            i for i in range(1, pose.total_residue() + 1)
            if pose.pdb_info().chain(i) == chain_a_id
        )
        res_b = frozenset(
            i for i in range(1, pose.total_residue() + 1)
            if pose.pdb_info().chain(i) == chain_b_id
        )

        n = 0
        for k in range(1, hbset.nhbonds() + 1):
            hb  = hbset.hbond(k)
            don = hb.don_res()
            acc = hb.acc_res()
            if (don in res_a and acc in res_b) or (don in res_b and acc in res_a):
                n += 1
        return float(n)
    except Exception as exc:
        print(f"  [hbonds] {exc}", file=sys.stderr)
        return float("nan")


def _shape_complementarity(pose) -> float:
    """
    Shape complementarity (0-1) via Rosetta's ShapeComplementarityFilter.
    Uses jump 1, which connects the two chains in a 2-chain complex.
    Returns NaN on failure (the filter may not be available in all builds).
    """
    try:
        from pyrosetta.rosetta.protocols.simple_filters import ShapeComplementarityFilter
        scf = ShapeComplementarityFilter()
        scf.jump_id(1)
        return float(scf.score(pose))
    except Exception as exc:
        print(f"  [sc] {exc}", file=sys.stderr)
        return float("nan")


def _kd_hydrophobicity(pose, chain_a_id: str, chain_b_id: str, cutoff: float = 8.0) -> float:
    """
    Mean Kyte-Doolittle hydrophobicity for Calpha atoms within cutoff Ang
    across the interface (both sides combined).
    """
    from pyrosetta.rosetta.core.id import AtomID

    c2 = cutoff * cutoff

    def _ca_xyz(pos):
        try:
            res = pose.residue(pos)
            return pose.xyz(AtomID(res.atom_index("CA"), pos))
        except Exception:
            return None

    pos_a = [i for i in range(1, pose.total_residue() + 1)
             if pose.pdb_info().chain(i) == chain_a_id]
    pos_b = [i for i in range(1, pose.total_residue() + 1)
             if pose.pdb_info().chain(i) == chain_b_id]

    xyz_b = [(ib, _ca_xyz(ib)) for ib in pos_b]
    xyz_b = [(ib, xb) for ib, xb in xyz_b if xb is not None]

    iface: set = set()
    for ia in pos_a:
        xa = _ca_xyz(ia)
        if xa is None:
            continue
        for ib, xb in xyz_b:
            dx = xa.x - xb.x
            dy = xa.y - xb.y
            dz = xa.z - xb.z
            if dx * dx + dy * dy + dz * dz <= c2:
                iface.add(ia)
                iface.add(ib)

    if not iface:
        return float("nan")
    vals = [_KD.get(pose.residue(p).name1(), 0.0) for p in iface]
    return float(sum(vals) / len(vals))


# ---------------------------------------------------------------------------
# Main per-PDB function
# ---------------------------------------------------------------------------

def compute_interface_metrics(
    complex_pdb: Path,
    chain_a_id: Optional[str] = None,
    chain_b_id: Optional[str] = None,
    do_minimize: bool = True,
    expected_mpnn_sequence: Optional[str] = None,
    sequence_chain: str = "B",
    design_label: str = "",
) -> Dict[str, Any]:
    """
    Compute all interface metrics for one complex PDB file.

    Parameters
    ----------
    complex_pdb          Path to a two-chain complex PDB (receptor + binder).
    chain_a_id           Receptor chain letter; None = auto-detect (longest chain).
    chain_b_id           Binder chain letter; None = auto-detect (shortest chain).
    do_minimize          If True, run sidechain-only minimisation before scoring.
    expected_mpnn_sequence  If given, verify the sequence on sequence_chain matches.
    sequence_chain       Chain letter used for sequence verification (default "B").
    design_label         Label written to the "design" column of the output CSV.

    Returns
    -------
    Dict with FIELDNAMES keys.  On any error the dict has NaN numeric values
    and a descriptive string in pyrosetta_status.
    """
    design = design_label or complex_pdb.stem
    exp_seq = (expected_mpnn_sequence or "").strip()

    try:
        import pyrosetta
    except ImportError:
        return _nan_row(design, "error:pyrosetta_not_installed", exp_seq, sequence_chain)

    tmp_path: Optional[Path] = None
    try:
        # Init (idempotent after first call)
        try:
            pyrosetta.init(_init_flags())
        except RuntimeError:
            pass

        if not complex_pdb.is_file():
            return _nan_row(design, f"error:pdb_not_found:{complex_pdb}", exp_seq, sequence_chain)

        # Strip HETATM (glycans/ions) + MODEL/ENDMDL (ColabFold multimer).
        # NAG glycans in the 6A95 crystal structure are loaded by PyRosetta's
        # carbohydrate module and corrupt chain A protein parsing unless removed.
        load_path = _prepare_pdb_for_rosetta(complex_pdb)
        if load_path != complex_pdb:
            tmp_path = load_path
            print(f"  [{design}] pre-processed PDB → {load_path.name} "
                  f"(HETATM/waters stripped, first MODEL only)",
                  file=sys.stderr)

        pose = pyrosetta.pose_from_pdb(str(load_path))

        if pose.total_residue() == 0:
            return _nan_row(design, "error:empty_pose", exp_seq, sequence_chain)

        # --- Chain detection ---------------------------------------------------
        chain_poses = _split_pose_by_chain(pose)
        if len(chain_poses) < 2:
            return _nan_row(
                design,
                f"error:only_{len(chain_poses)}_chain_found:"
                + "_".join(cid for cid, _ in chain_poses),
                exp_seq, sequence_chain,
            )

        if chain_a_id is None or chain_b_id is None:
            receptor_id, binder_id = _auto_detect_chains(chain_poses)
        else:
            receptor_id, binder_id = chain_a_id, chain_b_id

        present = {cid for cid, _ in chain_poses}
        missing = {receptor_id, binder_id} - present
        if missing:
            return _nan_row(
                design,
                f"error:chains_missing:{','.join(sorted(missing))}"
                f"_present:{','.join(sorted(present))}",
                exp_seq, sequence_chain,
            )

        chain_map = {cid: cp for cid, cp in chain_poses}
        print(
            f"  [{design}] receptor={receptor_id}({chain_map[receptor_id].total_residue()}aa)"
            f" binder={binder_id}({chain_map[binder_id].total_residue()}aa)",
            file=sys.stderr,
        )

        # --- Sequence verification (on binder chain by default) ----------------
        seq_chain = sequence_chain.strip() or binder_id
        obs_seq = _sequence_from_chain(pose, seq_chain)
        if exp_seq and _norm_seq(obs_seq) != _norm_seq(exp_seq):
            return _nan_row(design, "sequence_mismatch", exp_seq, seq_chain, obs_seq)

        # --- Score function ----------------------------------------------------
        from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory
        sfxn = ScoreFunctionFactory.create_score_function("ref2015")

        # --- Sidechain minimisation (cleans up unrelaxed AlphaFold clashes) ----
        if do_minimize:
            print(f"  [{design}] minimising sidechains ...", file=sys.stderr)
            _minimize_sidechains(pose, sfxn)
            # Re-split after minimisation so chain poses reflect new coordinates
            chain_poses = _split_pose_by_chain(pose)
            chain_map = {cid: cp for cid, cp in chain_poses}

        receptor_pose = chain_map[receptor_id]
        binder_pose   = chain_map[binder_id]

        # --- Split-score interface dG -----------------------------------------
        #   interface_dG = score(AB) - score(A_alone) - score(B_alone)
        #   This is the standard Rosetta ddG approach and does not depend on
        #   InterfaceAnalyzerMover API stability.
        score_complex  = _score(pose,          sfxn)
        score_receptor = _score(receptor_pose, sfxn)
        score_binder   = _score(binder_pose,   sfxn)
        interface_dg   = score_complex - score_receptor - score_binder

        print(
            f"  [{design}] score_AB={score_complex:.1f}  score_A={score_receptor:.1f}"
            f"  score_B={score_binder:.1f}  dG={interface_dg:.2f} REU",
            file=sys.stderr,
        )

        # --- Buried surface area (Ang^2) ---------------------------------------
        bsa = _compute_bsa(pose, receptor_pose, binder_pose)

        # --- Residue contacts (Cbeta < 8 Ang) ----------------------------------
        n_contacts = _count_contacts(pose, receptor_id, binder_id)

        # --- Cross-interface H-bonds ------------------------------------------
        hbonds = _count_hbonds(pose, receptor_id, binder_id)

        # --- Shape complementarity -------------------------------------------
        sc = _shape_complementarity(pose)

        # --- Mean Kyte-Doolittle hydrophobicity at interface ------------------
        kd_mean = _kd_hydrophobicity(pose, receptor_id, binder_id)

        out: Dict[str, Any] = {
            "design": design,
            "pyrosetta_binding_dG": interface_dg,
            "pyrosetta_interface_hbonds": hbonds,
            "pyrosetta_interface_unsat": float("nan"),   # not computed; IAM not used
            "pyrosetta_interface_sc": sc,
            "pyrosetta_interface_packstat": float("nan"),  # not computed; IAM not used
            "pyrosetta_interface_hydrophobicity_kd_mean": kd_mean,
            "pyrosetta_status": "ok",
            "fa_total_score": score_complex,
            "bsa": bsa,
            "n_contacts": n_contacts,
            "interface_delta": interface_dg,    # backward-compat alias
            "total_score": score_complex,        # backward-compat alias
            "expected_mpnn_sequence": exp_seq,
            "observed_chain_sequence": obs_seq,
            "sequence_chain_checked": seq_chain,
        }
        return out

    except Exception as exc:
        return _nan_row(design, f"error:{exc!s}", exp_seq, sequence_chain)

    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
        gc.collect()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compute interface metrics (split-score ddG) for protein complex PDBs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # --- Input modes ---
    ap.add_argument("pdb", nargs="?", help="Single complex PDB (single-PDB mode)")

    ap.add_argument(
        "--batch-csv",
        metavar="CSV",
        help="CSV / TSV with one PDB per row (batch-CSV mode)",
    )
    ap.add_argument(
        "--pdb-col",
        default="merged_pdb_path",
        help="Column containing PDB path in --batch-csv (default: merged_pdb_path)",
    )
    ap.add_argument(
        "--design-col",
        default="design_id",
        help="Column containing design label in --batch-csv (default: design_id)",
    )
    ap.add_argument(
        "--sequence-col",
        default="MPNN_sequence",
        help="Column containing expected sequence in --batch-csv (default: MPNN_sequence)",
    )

    # Legacy batch-dir mode (keeps backward compat with run_binding_energy_array.sh)
    ap.add_argument("--batch-dir",  metavar="DIR",
                    help="Directory with design_*/model/ sub-dirs (legacy mode)")
    ap.add_argument("--designs",    nargs="*",
                    help="Design names for --batch-dir mode")
    ap.add_argument("--model-file", default="model_5.crderr.pdb",
                    help="Model filename in each design dir (default: model_5.crderr.pdb)")

    # --- Chain specification ---
    ap.add_argument("--chain-a", default=None,
                    help="Receptor chain ID (default: auto-detect longest chain)")
    ap.add_argument("--chain-b", default=None,
                    help="Binder chain ID (default: auto-detect shortest chain)")
    ap.add_argument(
        "--interface",
        default=None,
        help="Legacy interface string e.g. A_B; parsed into --chain-a / --chain-b",
    )

    # --- Sequence validation ---
    ap.add_argument("--expected-sequence", default="",
                    help="Expected binder sequence (one-letter AA)")
    ap.add_argument("--sequence-chain", default="B",
                    help="Chain to check sequence on (default: B)")
    ap.add_argument("--skip-sequence-validation", action="store_true",
                    help="Skip expected-sequence check even if --expected-sequence is set")

    # --- Minimisation ---
    ap.add_argument(
        "--no-minimize",
        action="store_true",
        help="Skip sidechain minimisation (faster but less accurate for unrelaxed PDBs)",
    )
    ap.add_argument(
        "--fastrelax",
        action="store_true",
        help="(Kept for backward compat; ignored — use --no-minimize to disable minimisation)",
    )

    # --- Output ---
    ap.add_argument("-o", "--output", default="binding_energies.csv",
                    help="Output CSV path (default: binding_energies.csv)")

    args = ap.parse_args()

    # Respect SKIP_SEQUENCE_VALIDATION env var (set by array scripts)
    skip_seq = args.skip_sequence_validation or (
        os.environ.get("SKIP_SEQUENCE_VALIDATION", "0") == "1"
    )

    # Resolve chain IDs from legacy --interface string
    chain_a = args.chain_a
    chain_b = args.chain_b
    if args.interface and (chain_a is None or chain_b is None):
        parts = args.interface.replace("-", "_").split("_")
        if len(parts) == 2 and all(len(p.strip()) == 1 for p in parts):
            chain_a = chain_a or parts[0].strip()
            chain_b = chain_b or parts[1].strip()

    do_minimize = not args.no_minimize

    def _run_one(
        pdb: Path,
        design: str = "",
        expected_seq: str = "",
    ) -> Dict[str, Any]:
        return compute_interface_metrics(
            pdb,
            chain_a_id=chain_a,
            chain_b_id=chain_b,
            do_minimize=do_minimize,
            expected_mpnn_sequence=None if skip_seq else (expected_seq or None),
            sequence_chain=args.sequence_chain,
            design_label=design,
        )

    results: List[Dict[str, Any]] = []

    # --- Batch-CSV mode -------------------------------------------------------
    if args.batch_csv:
        csv_path = Path(args.batch_csv)
        sep = "\t" if csv_path.suffix.lower() in (".tsv", ".txt") else ","
        with csv_path.open(newline="") as f:
            reader = csv.DictReader(f, delimiter=sep)
            for row in reader:
                pdb_str = (row.get(args.pdb_col) or "").strip()
                if not pdb_str:
                    continue
                pdb = Path(pdb_str)
                design = (row.get(args.design_col) or pdb.stem).strip()
                expected_seq = (row.get(args.sequence_col) or args.expected_sequence or "").strip()
                r = _run_one(pdb, design, expected_seq)
                results.append(r)
                print(f"  -> {r['pyrosetta_status']}", file=sys.stderr)

    # --- Legacy batch-dir mode ------------------------------------------------
    elif args.batch_dir:
        base = Path(args.batch_dir)
        designs = args.designs or sorted(
            d.name for d in base.iterdir()
            if d.is_dir() and d.name.startswith("design_")
        )
        for d in designs:
            model_path = base / d / "model" / args.model_file
            if not model_path.exists():
                model_path = base / d / args.model_file
            if not model_path.exists():
                print(f"  [skip] {d}: model file not found", file=sys.stderr)
                continue
            r = _run_one(model_path, d, args.expected_sequence)
            results.append(r)
            print(f"  -> {r['pyrosetta_status']}", file=sys.stderr)

    # --- Single-PDB mode ------------------------------------------------------
    elif args.pdb:
        pdb = Path(args.pdb)
        if not pdb.is_file():
            print(f"ERROR: PDB not found: {pdb}", file=sys.stderr)
            return 1
        r = _run_one(pdb, expected_seq=args.expected_sequence)
        results.append(r)
        print(f"  -> {r['pyrosetta_status']}", file=sys.stderr)

    else:
        ap.print_help()
        return 1

    if not results:
        print("No results produced.", file=sys.stderr)
        return 1

    # --- Write output ---------------------------------------------------------
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    n_ok = sum(1 for r in results if r.get("pyrosetta_status") == "ok")
    print(f"\nWrote {out_path}: {len(results)} row(s), {n_ok} ok.", file=sys.stderr)

    # Non-zero exit if single PDB had an error
    if args.pdb and results and not str(results[0].get("pyrosetta_status", "")).startswith("ok"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
