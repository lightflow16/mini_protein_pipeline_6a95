#!/usr/bin/env python3
"""
Aggregate ProteinMPNN .fa outputs: per-sequence scores and summary stats.
Writes JSON (and optional CSV) for pipeline metrics alongside pipeline_data.csv.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List


SCORE_RE = re.compile(r"score=([\d.eE+-]+)")
MODEL_NAME_RE = re.compile(r"model_name=([^,\s]+)")
SEQ_REC_RE = re.compile(r"seq_recovery=([\d.eE+-]+)")


def parse_mpnn_fa(path: Path) -> List[Dict[str, Any]]:
    """Parse ProteinMPNN FASTA: header lines with score=, sequence lines."""
    rows: List[Dict[str, Any]] = []
    lines = path.read_text().splitlines()
    file_model_name = ""
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line.startswith(">"):
            i += 1
            continue
        seq = lines[i + 1].strip() if i + 1 < len(lines) else ""
        m = SCORE_RE.search(line)
        score = float(m.group(1)) if m else None
        gs = None
        if "global_score=" in line:
            gm = re.search(r"global_score=([\d.eE+-]+)", line)
            if gm:
                gs = float(gm.group(1))
        mm = MODEL_NAME_RE.search(line)
        if mm:
            file_model_name = mm.group(1)
        seq_recovery = None
        sr = SEQ_REC_RE.search(line)
        if sr:
            try:
                seq_recovery = float(sr.group(1))
            except ValueError:
                seq_recovery = None
        rows.append(
            {
                "file": str(path.name),
                "header": line[1:80],
                "score": score,
                "global_score": gs,
                "seq_recovery": seq_recovery,
                "model_name": file_model_name or "",
                "length": len(seq),
                "sequence": seq,
            }
        )
        i += 2
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize ProteinMPNN .fa metrics")
    ap.add_argument(
        "mpnn_out_dir",
        type=Path,
        help="ProteinMPNN --out_folder (contains seqs/*.fa)",
    )
    ap.add_argument("-o", "--json-out", type=Path, help="Write metrics JSON")
    ap.add_argument("--csv-out", type=Path, help="Optional per-sequence CSV")
    args = ap.parse_args()

    root = args.mpnn_out_dir
    fa_files = sorted(root.rglob("*.fa"))
    if not fa_files:
        print(f"No .fa under {root}", file=sys.stderr)
        return 1

    all_rows: List[Dict[str, Any]] = []
    for fa in fa_files:
        all_rows.extend(parse_mpnn_fa(fa))

    scored = [r for r in all_rows if r.get("score") is not None]
    scores = [r["score"] for r in scored]
    summary = {
        "n_fasta_files": len(fa_files),
        "n_sequences_parsed": len(all_rows),
        "n_with_score": len(scores),
        "score_min": min(scores) if scores else None,
        "score_max": max(scores) if scores else None,
        "score_mean": sum(scores) / len(scores) if scores else None,
        "best_score": min(scores) if scores else None,
    }
    out = {"summary": summary, "sequences": all_rows}

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, indent=2))
        print(f"Wrote {args.json_out}")

    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        keys = ["file", "score", "global_score", "seq_recovery", "model_name", "length", "header", "sequence"]
        with args.csv_out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in all_rows:
                w.writerow({k: r.get(k, "") for k in keys})
        print(f"Wrote {args.csv_out}")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
