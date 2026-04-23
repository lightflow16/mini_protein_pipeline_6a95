#!/usr/bin/env python3
"""
Build AF3 manifests for multiple SolubleMPNN temperature cohorts (e.g. T=0.4, 0.5, 0.8),
fill disulfide-loop pLDDT columns and multi-gate merge eligibility, then concatenate
all per-cohort manifests into one combined CSV.

Calls ``006_local_build_af3_manifest.py`` once per cohort.

WHAT IT DOES:
  For each (input_csv, af3_root, output_manifest) triple:
  - Maps design rows to AF3 fold directories
  - Extracts pLDDT, PAE, disulfide-loop metrics
  - Applies merge gates (global pLDDT ≥ 90, worst-loop min ≥ 72 by default)
  - Writes per-cohort manifest CSVs
  Then concatenates them to combined_output_csv.

USAGE:
  # Edit the RUNS table below to point at your input CSVs and AF3 output folders,
  # OR pass all paths on the command line (see --help):

  python 007_local_build_three_t_manifests.py \\
    --af3-root output/alphafold_server/16apr2026 \\
    --input-csvs data/inputs/top200_T04.csv data/inputs/top200_T05.csv data/inputs/top200_T08.csv \\
    --output-manifests data/inputs/top200_T04_manifest.csv data/inputs/top200_T05_manifest.csv data/inputs/top200_T08_manifest.csv \\
    --af3-subdirs t04_soluble t05_soluble t08_soluble \\
    --combined-output data/inputs/all_three_t_manifest.csv

  # Or use the hardcoded RUNS table (edit below for your file layout):
  python 007_local_build_three_t_manifests.py

Optional flags:
  --run-merge         Run align_toxin_cif_to_6a95_native_site.py for eligible designs
  --force-merge       Re-run merge even if *_merged_6a95_metrics.json already exists
  --enable-relaxed-merge  Relax gates to global ≥ 88, worst-loop min ≥ 75
  --plddt-threshold   Override global pLDDT gate (default 90)
  --min-worst-loop-plddt  Override worst-loop pLDDT gate (default 72)
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

# ─── Locate build script ──────────────────────────────────────────────────────
# This script lives in github_pipeline/; the build script is in the same folder.
HERE = Path(__file__).resolve().parent
BUILD = HERE / "006_local_build_af3_manifest.py"


# ─── Hardcoded RUNS (edit for your file layout) ───────────────────────────────
# Each tuple: (input_csv, af3_folder, output_manifest_csv)
# af3_folder: directory containing fold_* subdirectories from AlphaFold Server.
# Set to [] to use --input-csvs / --af3-subdirs / --output-manifests on the CLI.
# If both are provided, CLI args override the table.

def _default_runs(pipeline_root: Path) -> list[tuple[Path, Path, Path]]:
    """Default cohort layout (mirrors the project's data/inputs + output structure)."""
    af3 = pipeline_root / "output" / "alphafold_server"
    d = pipeline_root / "data" / "inputs"
    return [
        (
            d / "colabfold_top200_ranked_cys_native_match.csv",
            af3 / "15apr2026",
            d / "colabfold_top200_ranked_cys_native_match_af3_15apr2026_manifest_4disulf_loops.csv",
        ),
        (
            d / "colabfold_top200_ranked_cys_native_match_soluble_260820_T05.csv",
            af3 / "16apr2026" / "t05_soluble",
            d / "colabfold_top200_ranked_cys_native_match_soluble_260820_T05_af3_16apr2026_manifest_4disulf_loops.csv",
        ),
        (
            d / "colabfold_top200_ranked_cys_native_match_soluble_260823_T08.csv",
            af3 / "16apr2026" / "t08_soluble",
            d / "colabfold_top200_ranked_cys_native_match_soluble_260823_T08_af3_16apr2026_manifest_4disulf_loops.csv",
        ),
    ]


def _find_pipeline_root() -> Path:
    """Walk up until we find a folder that looks like the pipeline root."""
    candidate = HERE
    for _ in range(5):
        if (candidate / "data" / "inputs").is_dir() or (candidate / "output").is_dir():
            return candidate
        candidate = candidate.parent
    return HERE


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline-root", type=Path, default=None,
                    help="Root of project (default: auto-detected from folder structure)")
    ap.add_argument("--af3-root", type=Path, default=None,
                    help="Root of AF3 outputs (parent of dated subfolders)")
    ap.add_argument("--input-csvs", nargs="+", type=Path, default=None,
                    help="Per-cohort input CSVs (one per cohort)")
    ap.add_argument("--output-manifests", nargs="+", type=Path, default=None,
                    help="Per-cohort output manifest CSVs (same count as --input-csvs)")
    ap.add_argument("--af3-subdirs", nargs="+", default=None,
                    help="Subfolder names under --af3-root for each cohort")
    ap.add_argument("--combined-output", type=Path, default=None,
                    help="Path for concatenated combined manifest CSV")
    ap.add_argument("--run-merge", action="store_true",
                    help="Run align_toxin_cif_to_6a95_native_site.py for eligible designs")
    ap.add_argument("--force-merge", action="store_true",
                    help="Re-run align even if merged metrics JSON already exists")
    ap.add_argument("--enable-relaxed-merge", action="store_true",
                    help="Relax merge gates to global ≥ 88, worst-loop min ≥ 75")
    ap.add_argument("--plddt-threshold", type=float, default=None,
                    help="Override global pLDDT gate (default 90)")
    ap.add_argument("--min-worst-loop-plddt", type=float, default=None,
                    help="Override worst-loop pLDDT gate (default 72)")
    args = ap.parse_args()

    if not BUILD.is_file():
        print(f"ERROR: build script not found: {BUILD}", file=sys.stderr)
        print("  Ensure 006_local_build_af3_manifest.py is in the same folder.", file=sys.stderr)
        return 1

    pipeline_root = args.pipeline_root or _find_pipeline_root()

    # Build runs list
    if args.input_csvs and args.output_manifests and args.af3_root and args.af3_subdirs:
        if len(args.input_csvs) != len(args.output_manifests) or len(args.input_csvs) != len(args.af3_subdirs):
            print("ERROR: --input-csvs, --output-manifests, --af3-subdirs must have equal lengths.", file=sys.stderr)
            return 1
        runs = [
            (inp, args.af3_root / sub, out)
            for inp, sub, out in zip(args.input_csvs, args.af3_subdirs, args.output_manifests)
        ]
        combined_out = args.combined_output or (pipeline_root / "data" / "inputs" / "combined_three_t_manifest.csv")
    elif args.input_csvs or args.output_manifests or args.af3_subdirs:
        print("ERROR: provide all of --input-csvs, --output-manifests, --af3-root, --af3-subdirs together.", file=sys.stderr)
        return 1
    else:
        runs = _default_runs(pipeline_root)
        combined_out = args.combined_output or (
            pipeline_root / "data" / "inputs" / "colabfold_top200_soluble_three_t_af3_manifest_4disulf_loops.csv"
        )

    skip_merge = not args.run_merge

    for inp, af3, out in runs:
        if not inp.is_file():
            print(f"Skip: missing input CSV {inp}", file=sys.stderr)
            continue
        if not af3.is_dir():
            print(f"Skip: missing AF3 folder {af3}", file=sys.stderr)
            continue
        cmd = [
            sys.executable, str(BUILD),
            "--input-csv", str(inp),
            "--af3-root", str(af3),
            "--output-csv", str(out),
        ]
        if skip_merge:
            cmd.append("--skip-merge")
        if args.force_merge:
            cmd.append("--force-merge")
        if args.enable_relaxed_merge:
            cmd.append("--enable-relaxed-merge")
        if args.plddt_threshold is not None:
            cmd.extend(["--plddt-threshold", str(args.plddt_threshold)])
        if args.min_worst_loop_plddt is not None:
            cmd.extend(["--min-worst-loop-plddt", str(args.min_worst_loop_plddt)])
        print("Running:", " ".join(cmd), file=sys.stderr)
        r = subprocess.run(cmd, cwd=str(pipeline_root))
        if r.returncode != 0:
            return r.returncode

    # Concatenate per-cohort manifests
    parts = [out for _, _, out in runs if out.is_file()]
    if len(parts) < 2:
        print("Fewer than 2 manifest CSVs produced — skipping concatenation.", file=sys.stderr)
        return 0

    header: list[str] | None = None
    all_rows: list[dict[str, str]] = []
    for p in parts:
        with p.open(newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            if header is None:
                header = list(r.fieldnames or [])
            elif list(r.fieldnames or []) != header:
                print(f"Header mismatch in {p.name} — skipping concatenation.", file=sys.stderr)
                return 1
            all_rows.extend(list(r))

    combined_out.parent.mkdir(parents=True, exist_ok=True)
    with combined_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"Combined manifest: {combined_out}  ({len(all_rows)} rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
