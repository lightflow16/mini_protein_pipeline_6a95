#!/usr/bin/env python3
"""
Build a "Selection Summary" table (Top N finalists) from a colabfold_top200 AF3 manifest CSV.

Primary ranking: lowest CA RMSD vs native 6A95 chain B (backbone mimicry).
RMSD is taken from the manifest when present; otherwise backfilled from
``*_merged_6a95_metrics.json`` under --metrics-root so every completed merge on disk
is eligible (manifest rows are sometimes missing RMSD after gate / CSV refresh skew).

Tie-break: higher worst_loop_plddt (stricter loop confidence), then lower global_score.

Optional: merge PyRosetta interface dG from a CSV produced by
final/pipeline/validation/compute_binding_energy.py (batch mode), keyed by MPNN_sequence.

Example:
  python3 scripts/build_selection_summary_table.py \\
    --manifest data/inputs/colabfold_top200_soluble_three_t_af3_16apr2026_manifest_4disulf_loops.csv \\
    --metrics-root output/alphafold_server \\
    --top 20 \\
    -o output/reports/selection_summary_top20.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _float(s: str) -> Optional[float]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _plddt_for_best_model(row: Dict[str, str]) -> Tuple[str, Optional[float]]:
    """Map max_plddt_model like 'Model 0' -> numeric from model_0_plDDT."""
    label = (row.get("max_plddt_model") or "").strip()
    m = re.search(r"Model\s+(\d+)", label, re.I)
    if not m:
        return label, None
    k = m.group(1)
    key = f"model_{k}_plDDT"
    return label, _float(row.get(key, ""))


def load_merged_metrics_by_fold(metrics_root: Path) -> Dict[str, Dict[str, Any]]:
    """
    Index ``*_merged_6a95_metrics.json`` by parent folder name (``af3_fold_folder``).
    Last file wins if multiple JSON exist in the same directory.
    """
    out: Dict[str, Dict[str, Any]] = {}
    if not metrics_root.is_dir():
        return out
    for p in sorted(metrics_root.rglob("*_merged_6a95_metrics.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except (json.JSONDecodeError, OSError):
            continue
        fold = p.parent.name
        rmsd = data.get("toxin_ca_rmsd_vs_native_chain_B_after_align")
        iface = data.get("pseudo_dockq_lrms_binder_ca_A")
        dockq = data.get("pseudo_dockq_score")
        out[fold] = {
            "metrics_json_path": str(p),
            "merged_pdb_path": (data.get("merged_output") or "").strip(),
            "rmsd_from_json": float(rmsd) if isinstance(rmsd, (int, float)) else None,
            "interface_lrms_binder_ca_A": float(iface) if isinstance(iface, (int, float)) else None,
            "pseudo_dockq_score": float(dockq) if isinstance(dockq, (int, float)) else None,
            "atom_plddt_mean": data.get("alphafold_server_atom_plddt_mean"),
            "pae_mean": data.get("alphafold_server_pae_mean"),
        }
    return out


def _effective_rmsd(row: Dict[str, str], metrics: Optional[Dict[str, Any]]) -> Optional[float]:
    r = _float(row.get("merge_rmsd_to_native_chain_B", ""))
    if r is not None:
        return r
    if metrics and metrics.get("rmsd_from_json") is not None:
        return float(metrics["rmsd_from_json"])
    return None


def _load_pyrosetta_by_sequence(path: Path) -> Dict[str, Dict[str, Any]]:
    """Map normalized MPNN sequence -> last row (design, dG, status)."""
    out: Dict[str, Dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        for row in r:
            seq = (row.get("expected_mpnn_sequence") or "").strip().replace(" ", "")
            if not seq:
                continue
            out[seq] = {
                "pyrosetta_design": row.get("design", ""),
                "pyrosetta_binding_dG": _float(row.get("pyrosetta_binding_dG", "")),
                "pyrosetta_status": (row.get("pyrosetta_status") or "").strip(),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="colabfold_top200 manifest CSV (e.g. *_manifest*.csv under data/inputs/)",
    )
    ap.add_argument("--top", type=int, default=20, help="How many rows to keep (default: 20)")
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV (default: output/reports/selection_summary_top{N}.csv next to manifest)",
    )
    ap.add_argument(
        "--pyrosetta-csv",
        type=Path,
        default=None,
        help="Optional binding energies CSV with expected_mpnn_sequence + pyrosetta_binding_dG",
    )
    ap.add_argument(
        "--metrics-root",
        type=Path,
        default=None,
        help=(
            "Root directory to scan for *_merged_6a95_metrics.json (default: "
            "<project>/output/alphafold_server)"
        ),
    )
    ap.add_argument(
        "--manifest-rmsd-only",
        action="store_true",
        help="Legacy mode: only rows with numeric merge_rmsd_to_native_chain_B in the CSV (ignore JSON).",
    )
    args = ap.parse_args()

    manifest = args.manifest.expanduser().resolve()
    if not manifest.is_file():
        raise SystemExit(f"Manifest not found: {manifest}")

    root = manifest.parent.parent.parent
    metrics_root = args.metrics_root
    if metrics_root is None:
        metrics_root = root / "output" / "alphafold_server"
    else:
        metrics_root = metrics_root.expanduser().resolve()
    metrics_by_fold = {} if args.manifest_rmsd_only else load_merged_metrics_by_fold(metrics_root)
    if not args.manifest_rmsd_only and not metrics_root.is_dir():
        print(f"Warning: --metrics-root is missing or not a directory: {metrics_root}", file=sys.stderr)

    rosetta_by_seq: Dict[str, Dict[str, Any]] = {}
    if args.pyrosetta_csv and args.pyrosetta_csv.is_file():
        rosetta_by_seq = _load_pyrosetta_by_sequence(args.pyrosetta_csv.expanduser().resolve())

    rows_in: List[Tuple[Dict[str, str], Optional[Dict[str, Any]]]] = []
    with manifest.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise SystemExit("Empty manifest")
        for row in reader:
            folder = (row.get("af3_fold_folder") or "").strip()
            if not folder:
                continue
            m = metrics_by_fold.get(folder)
            if args.manifest_rmsd_only:
                rmsd = _float(row.get("merge_rmsd_to_native_chain_B", ""))
                if rmsd is None:
                    continue
                rows_in.append((row, None))
                continue
            # Include if manifest has RMSD or merged metrics JSON exists for this fold
            has_csv_rmsd = _float(row.get("merge_rmsd_to_native_chain_B", "")) is not None
            if has_csv_rmsd or m is not None:
                rows_in.append((row, m))

    def sort_key(
        item: Tuple[Dict[str, str], Optional[Dict[str, Any]]],
    ) -> Tuple[float, float, float]:
        r, m = item
        eff = _effective_rmsd(r, m)
        rmsd = eff if eff is not None else 999.0
        worst = _float(r.get("worst_loop_plddt", "")) or -999.0
        g = _float(r.get("global_score", "")) or 999.0
        # ascending RMSD, descending worst_loop, ascending global_score
        return (rmsd, -worst, g)

    rows_in.sort(key=sort_key)
    picked = rows_in[: max(1, args.top)]

    out_path = args.output
    if out_path is None:
        # manifest is typically data/inputs/<name>.csv → project root is parents[3]
        root = manifest.parent.parent.parent
        rep = root / "output" / "reports"
        if not root.is_dir():
            rep = Path("output/reports")
        rep.mkdir(parents=True, exist_ok=True)
        out_path = rep / f"selection_summary_top{args.top}_{manifest.stem}.csv"
    else:
        out_path = out_path.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

    out_fields = [
        "selection_rank",
        "design_id",
        "mpnn_global_score",
        "mpnn_score",
        "confidence_best_model",
        "plddt_at_best_model",
        "worst_loop_plddt",
        "merge_rmsd_to_native_chain_B_A",
        "rmsd_source",
        "merge_interface_rmsd_ca_A",
        "merged_pdb_path",
        "pseudo_dockq_score_metrics",
        "pyrosetta_binding_dG_REU",
        "pyrosetta_status",
        "T",
        "colabfold_rank",
        "Sr_No",
        "af3_fold_folder",
        "metrics_json_path",
        "MPNN_sequence",
    ]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_fields)
        w.writeheader()
        for i, (row, mextra) in enumerate(picked, start=1):
            label, plddt_best = _plddt_for_best_model(row)
            seq = (row.get("MPNN_sequence") or "").strip().replace(" ", "")
            pr = rosetta_by_seq.get(seq, {})
            csv_rmsd = _float(row.get("merge_rmsd_to_native_chain_B", ""))
            eff = _effective_rmsd(row, mextra)
            if csv_rmsd is not None:
                rmsd_out = f"{csv_rmsd:.4f}"
                rsrc = "manifest_csv"
            elif eff is not None:
                rmsd_out = f"{eff:.4f}"
                rsrc = "merged_6a95_metrics_json"
            else:
                rmsd_out = ""
                rsrc = ""
            iface_csv = (row.get("merge_interface_rmsd_ca_A") or "").strip()
            if not iface_csv and mextra and mextra.get("interface_lrms_binder_ca_A") is not None:
                iface_csv = f"{mextra['interface_lrms_binder_ca_A']:.4f}"
            dockq_m = ""
            if mextra and mextra.get("pseudo_dockq_score") is not None:
                dockq_m = f"{mextra['pseudo_dockq_score']:.6f}"
            merged_pdb = (mextra or {}).get("merged_pdb_path") or ""
            mj_path = (mextra or {}).get("metrics_json_path") or ""
            w.writerow(
                {
                    "selection_rank": i,
                    "design_id": (row.get("basename") or "").strip(),
                    "mpnn_global_score": (row.get("global_score") or "").strip(),
                    "mpnn_score": (row.get("score") or "").strip(),
                    "confidence_best_model": label,
                    "plddt_at_best_model": "" if plddt_best is None else f"{plddt_best:.4f}",
                    "worst_loop_plddt": (row.get("worst_loop_plddt") or "").strip(),
                    "merge_rmsd_to_native_chain_B_A": rmsd_out,
                    "rmsd_source": rsrc,
                    "merge_interface_rmsd_ca_A": iface_csv,
                    "merged_pdb_path": merged_pdb,
                    "pseudo_dockq_score_metrics": dockq_m,
                    "pyrosetta_binding_dG_REU": ""
                    if pr.get("pyrosetta_binding_dG") is None
                    else f"{pr['pyrosetta_binding_dG']:.6f}",
                    "pyrosetta_status": pr.get("pyrosetta_status", ""),
                    "T": (row.get("T") or "").strip(),
                    "colabfold_rank": (row.get("colabfold_rank") or "").strip(),
                    "Sr_No": (row.get("Sr No") or "").strip(),
                    "af3_fold_folder": (row.get("af3_fold_folder") or "").strip(),
                    "metrics_json_path": mj_path,
                    "MPNN_sequence": seq,
                }
            )

    n_pool = len(rows_in)
    print(f"Wrote {len(picked)} rows -> {out_path} (pool size {n_pool} manifest rows with merge CSV RMSD and/or metrics JSON; scanned {metrics_root})")
    if not rosetta_by_seq:
        print(
            "Note: pyrosetta_binding_dG_REU columns are empty. "
            "Run PyRosetta on merged complexes and pass --pyrosetta-csv to join by MPNN_sequence."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
