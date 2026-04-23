#!/usr/bin/env python3
"""
Headless PyMOL image renderer for MPNN binder candidates.

WHAT IT DOES:
  For each design with an AF3-merged complex PDB and binder CIF, renders:
    {design_id}_complex.png  — receptor (chain A, gray) + binder (chain B, rainbow)
                               with cysteine side-chains as yellow sticks
    {design_id}_binder.png   — binder alone (rainbow N→C), Cys yellow sticks

  Also writes a pymol_images_manifest.json used by 017_local_build_full_results_table.py
  to embed images inline in the HTML results table.

REQUIRES:
  PyMOL with Python API (pymol2 package).
    - macOS:  /Applications/PyMOL.app/Contents/bin/python 016_local_render_pymol_images.py
    - Linux:  conda install -c conda-forge -c schrodinger pymol-bundle
              python 016_local_render_pymol_images.py
    - Or:     pip install pymol-open-source (community build)

USAGE:
  # Minimal — auto-detects project root from folder layout:
  python 016_local_render_pymol_images.py

  # Explicit paths:
  python 016_local_render_pymol_images.py \\
    --selection-csv output/reports/selection_summary_top25.csv \\
    --manifest      data/inputs/colabfold_top200_soluble_three_t_af3_manifest.csv \\
    --af3-root      output/alphafold_server \\
    --out-dir       output/figures/pymol_views

  # macOS with PyMOL.app:
  /Applications/PyMOL.app/Contents/bin/python 016_local_render_pymol_images.py \\
    --selection-csv output/reports/selection_summary_top25.csv ...
"""

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

# ── Try import pymol2 ─────────────────────────────────────────────────────────
try:
    import pymol2
except ImportError:
    print("ERROR: pymol2 not importable.", file=sys.stderr)
    print("  macOS:  run with /Applications/PyMOL.app/Contents/bin/python", file=sys.stderr)
    print("  Linux:  conda install -c conda-forge -c schrodinger pymol-bundle", file=sys.stderr)
    print("  Or:     pip install pymol-open-source", file=sys.stderr)
    sys.exit(1)


def _find_pipeline_root(start: Path) -> Path:
    """Walk up to find the project root (has data/inputs/ and output/)."""
    candidate = start
    for _ in range(6):
        if (candidate / "data" / "inputs").is_dir() and (candidate / "output").is_dir():
            return candidate
        candidate = candidate.parent
    return start


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline-root", type=Path, default=None,
                    help="Project root (contains data/inputs/ and output/). Auto-detected if omitted.")
    ap.add_argument("--selection-csv", type=Path, default=None,
                    help="Top-N selection summary CSV (from 014_local_build_selection_summary.py). "
                         "Default: output/reports/selection_summary_top25_*.csv (first match)")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="Combined 3-T manifest CSV (from 007_local_build_three_t_manifests.py). "
                         "Default: data/inputs/colabfold_top200_soluble_three_t_*manifest*.csv (first match)")
    ap.add_argument("--af3-root", type=Path, default=None,
                    help="Root of AlphaFold Server outputs (contains dated subfolders). "
                         "Default: output/alphafold_server")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Where to write PNG images and manifest JSON. Default: output/figures/pymol_views")
    ap.add_argument("--img-w-complex", type=int, default=560)
    ap.add_argument("--img-h-complex", type=int, default=420)
    ap.add_argument("--img-w-binder", type=int, default=380)
    ap.add_argument("--img-h-binder", type=int, default=380)
    ap.add_argument("--dpi", type=int, default=130)
    return ap.parse_args()


def _glob_first(pattern: str) -> str | None:
    matches = sorted(glob.glob(pattern, recursive=True))
    return matches[0] if matches else None


def render_complex(pdb_path: str, out_png: str, w: int, h: int, dpi: int) -> bool:
    """Receptor (chain A) gray cartoon, binder (chain B) rainbow spectrum, Cys yellow sticks."""
    try:
        with pymol2.PyMOL() as p:
            cmd = p.cmd
            cmd.feedback("disable", "all", "everything")
            cmd.load(pdb_path, "cplx")
            cmd.bg_color("white")
            cmd.hide("everything")
            cmd.show("cartoon", "cplx")
            cmd.color("grey", "chain A and cplx")
            cmd.spectrum("resi", "rainbow", "chain B and cplx")
            cmd.show("sticks", "resn CYS and cplx")
            cmd.color("yellow", "resn CYS and name SG and cplx")
            cmd.set("cartoon_transparency", 0.15, "chain A and cplx")
            cmd.orient("cplx")
            cmd.zoom("cplx", 1.8)
            cmd.png(out_png, width=w, height=h, dpi=dpi, ray=0)
        return os.path.getsize(out_png) > 1000
    except Exception as e:
        print(f"    ERROR complex render: {e}")
        return False


def render_binder(cif_path: str, out_png: str, w: int, h: int, dpi: int) -> bool:
    """Binder alone: rainbow N→C cartoon, Cys yellow sticks."""
    try:
        with pymol2.PyMOL() as p:
            cmd = p.cmd
            cmd.feedback("disable", "all", "everything")
            cmd.load(cif_path, "binder")
            cmd.bg_color("white")
            cmd.hide("everything")
            cmd.show("cartoon", "binder")
            cmd.spectrum("resi", "rainbow", "binder")
            cmd.show("sticks", "resn CYS and binder")
            cmd.color("yellow", "resn CYS and name SG and binder")
            cmd.set("cartoon_loop_radius", 0.28)
            cmd.orient("binder")
            cmd.zoom("binder", 3)
            cmd.png(out_png, width=w, height=h, dpi=dpi, ray=0)
        return os.path.getsize(out_png) > 1000
    except Exception as e:
        print(f"    ERROR binder render: {e}")
        return False


def main() -> int:
    args = parse_args()

    root = args.pipeline_root or _find_pipeline_root(Path(__file__).resolve().parent)
    print(f"Pipeline root: {root}")

    # ── Resolve paths ─────────────────────────────────────────────────────────
    sel_csv = args.selection_csv or Path(
        _glob_first(str(root / "output/reports/selection_summary_top25*.csv")) or
        _glob_first(str(root / "output/reports/selection_summary_top20*.csv")) or ""
    )
    manifest = args.manifest or Path(
        _glob_first(str(root / "data/inputs/colabfold_top200_soluble_three_t_*manifest*.csv")) or ""
    )
    af3_root = args.af3_root or (root / "output" / "alphafold_server")
    out_dir  = args.out_dir  or (root / "output" / "figures" / "pymol_views")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not sel_csv or not Path(sel_csv).is_file():
        print(f"ERROR: selection CSV not found: {sel_csv}", file=sys.stderr)
        print("  Run 014_local_build_selection_summary.py first, then pass --selection-csv", file=sys.stderr)
        return 1
    if not manifest or not Path(manifest).is_file():
        print(f"ERROR: manifest CSV not found: {manifest}", file=sys.stderr)
        print("  Run 007_local_build_three_t_manifests.py first, then pass --manifest", file=sys.stderr)
        return 1

    print(f"Selection CSV: {sel_csv}")
    print(f"Manifest:      {manifest}")
    print(f"AF3 root:      {af3_root}")
    print(f"Output dir:    {out_dir}")

    # ── Collect designs ───────────────────────────────────────────────────────
    designs: dict[str, dict] = {}

    # Pass 1: top-N selection (highest priority)
    with open(sel_csv) as f:
        for row in csv.DictReader(f):
            merged = row.get("merged_pdb_path", "").strip()
            if not merged or not os.path.exists(merged):
                continue
            binder_cif = merged.replace("_merged_6a95_AB.pdb", ".cif")
            if not os.path.exists(binder_cif):
                print(f"  WARN: binder CIF missing: {binder_cif}")
                continue
            key = Path(merged).stem.replace("_merged_6a95_AB", "")
            designs[key] = {
                "merged_pdb": merged,
                "binder_cif": binder_cif,
                "sel_rank":   row.get("selection_rank", "").strip(),
                "basename":   row.get("design_id", key),
            }

    # Pass 2: remaining folded designs from manifest
    with open(manifest) as f:
        for row in csv.DictReader(f):
            if row.get("fold_merge_status", "").strip() != "done":
                continue
            af3_folder = row.get("af3_fold_folder", "").strip()
            if not af3_folder:
                continue
            pattern = str(af3_root / "**" / af3_folder / "*_merged_6a95_AB.pdb")
            matches = sorted(glob.glob(pattern, recursive=True))
            if not matches:
                continue
            merged = next((m for m in matches if "_model_0_merged" in m), matches[0])
            binder_cif = merged.replace("_merged_6a95_AB.pdb", ".cif")
            if not os.path.exists(binder_cif):
                continue
            key = Path(merged).stem.replace("_merged_6a95_AB", "")
            if key not in designs:
                designs[key] = {
                    "merged_pdb": merged,
                    "binder_cif": binder_cif,
                    "sel_rank":   "",
                    "basename":   af3_folder,
                }

    print(f"\nFound {len(designs)} designs with merged PDB + binder CIF.")

    # ── Render ────────────────────────────────────────────────────────────────
    manifest_out: dict = {}
    success = skipped = failed = 0

    sorted_keys = sorted(designs.keys(), key=lambda k: (
        int(designs[k]["sel_rank"]) if designs[k]["sel_rank"] else 999, k
    ))

    for key in sorted_keys:
        d = designs[key]
        rank_str = f"[rank {d['sel_rank']}]" if d["sel_rank"] else "[unranked]"
        complex_png = out_dir / f"{key}_complex.png"
        binder_png  = out_dir / f"{key}_binder.png"

        c_done = complex_png.exists() and complex_png.stat().st_size > 1000
        b_done = binder_png.exists()  and binder_png.stat().st_size  > 1000

        if c_done and b_done:
            print(f"  skip (cached) {rank_str} {key[:60]}")
            manifest_out[key] = {"complex_png": str(complex_png), "binder_png": str(binder_png)}
            skipped += 1
            continue

        print(f"  rendering {rank_str} {key[:60]}")
        ok_c = c_done or render_complex(d["merged_pdb"], str(complex_png),
                                        args.img_w_complex, args.img_h_complex, args.dpi)
        ok_b = b_done or render_binder(d["binder_cif"],  str(binder_png),
                                       args.img_w_binder, args.img_h_binder, args.dpi)

        if ok_c and ok_b:
            manifest_out[key] = {"complex_png": str(complex_png), "binder_png": str(binder_png)}
            success += 1
        else:
            failed += 1
            print(f"    FAILED  ok_c={ok_c}  ok_b={ok_b}")

    manifest_path = out_dir / "pymol_images_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest_out, f, indent=2)

    print(f"\nDone: {success} rendered, {skipped} cached, {failed} failed")
    print(f"Manifest: {manifest_path}")
    print("\nNext step: python 017_local_build_full_results_table.py")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
