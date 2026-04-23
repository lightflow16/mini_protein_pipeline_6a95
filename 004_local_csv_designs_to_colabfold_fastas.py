#!/usr/bin/env python3
"""
Turn consolidated input_mpnn_file.csv (design rows) into one FASTA per row.

colabfold_mpnn_complex_6a95_chainA.ipynb uses read_first_fasta_record(): one
file == one ColabFold job. Multi-record files like 6A95_protein_only.fa only
fold the first design unless you split them.

Skips the native reference row (Sr No == 1 and/or basename 6A95_chain_B_native).

Example:
  python3 csv_designs_to_colabfold_input_fastas.py \\
    -i input_mpnn_all_runs.csv \\
    -o ./input_fasta_one_per_design \\
    --header-style sr_no_chunk
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def safe_name(s: str) -> str:
    s = re.sub(r"[^\w.\-]+", "_", s.strip())
    return (s[:180] if len(s) > 180 else s) or "design"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-i", "--input-csv", required=True, type=Path)
    ap.add_argument("-o", "--out-dir", required=True, type=Path, help="Directory for *.fa (created)")
    ap.add_argument(
        "--header-style",
        choices=("sr_no_chunk", "sr_no", "basename_sr"),
        default="sr_no_chunk",
        help="FASTA header line after '>'",
    )
    ap.add_argument(
        "--skip-native",
        action="store_true",
        default=True,
        help="Skip WT row (Sr No 1, native basename)",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    if "MPNN_sequence" not in df.columns:
        raise SystemExit("CSV must contain MPNN_sequence")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for _, row in df.iterrows():
        sr = row.get("Sr No", row.get("Sr_No", ""))
        basename = str(row.get("basename", "") or "")
        if args.skip_native:
            if str(sr).strip() in ("1", "1.0") or basename == "6A95_chain_B_native":
                continue
        seq = str(row["MPNN_sequence"]).strip().upper().replace(" ", "").replace("\n", "")
        seq = "".join(c for c in seq if c in STANDARD_AA or c in "/:")
        if not seq:
            continue

        if args.header_style == "sr_no_chunk":
            tag = str(row.get("sr_no_chunk", "") or "").strip()
            if not tag or tag.lower() == "nan":
                tag = f"sr_{sr}"
        elif args.header_style == "sr_no":
            tag = f"sr_{sr}"
        else:
            sn = str(row.get("sr_no_chunk", "") or "").strip()
            tag = f"{safe_name(basename)}_{sn}" if sn else safe_name(basename)

        fname = safe_name(f"{n + 1:06d}_{tag}.fa")
        out = args.out_dir / fname

        hdr = f">{tag}"
        out.write_text(f"{hdr}\n{seq}\n", encoding="utf-8")
        n += 1

    print(f"Wrote {n} FASTA file(s) -> {args.out_dir}")
    print("Point colabfold_mpnn_complex_6a95_chainA.ipynb input_dir / mpnn_fasta_source_root here.")


if __name__ == "__main__":
    main()
