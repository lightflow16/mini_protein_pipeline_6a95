#!/usr/bin/env python3
"""One SLURM array task: read manifest line, optional MPNN sequence check, then PyRosetta."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

# Same package as compute_binding_energy
_VALIDATION_DIR = Path(__file__).resolve().parent
if str(_VALIDATION_DIR) not in sys.path:
    sys.path.insert(0, str(_VALIDATION_DIR))

from compute_binding_energy import (  # noqa: E402
    FIELDNAMES,
    compute_interface_metrics,
)


def main() -> int:
    manifest = Path(os.environ.get("MANIFEST_TSV", ""))
    if not manifest.is_file():
        print("ERROR: MANIFEST_TSV must point to manifest.tsv", file=sys.stderr)
        return 1
    task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    out_dir = Path(os.environ.get("OUT_DIR", "."))
    lines = [ln for ln in manifest.read_text().splitlines() if ln.strip()]
    if task_id < 0 or task_id >= len(lines):
        print(f"ERROR: task id {task_id} out of range (0..{len(lines) - 1})", file=sys.stderr)
        return 1

    parts = lines[task_id].split("\t")
    while len(parts) < 5:
        parts.append("")
    abs_path, exp, chain, design_hash, rel = parts[0], parts[1], parts[2], parts[3], parts[4]

    design_name = Path(abs_path).stem
    if design_hash:
        design_name = f"{design_hash}__{design_name}"

    interface_str = os.environ.get("PYROSETTA_INTERFACE", "A_B")
    do_relax = os.environ.get("FASTRELAX", "0") == "1"
    skip_val = os.environ.get("SKIP_SEQUENCE_VALIDATION", "0") == "1"
    exp_use = None
    if not skip_val and (exp or "").strip():
        exp_use = exp.strip()

    r = compute_interface_metrics(
        Path(abs_path),
        interface_str,
        do_relax,
        expected_mpnn_sequence=exp_use,
        sequence_chain=(chain or "A").strip(),
    )

    if r is None:
        return 1

    row = {
        "design": design_name,
        **r,
    }
    safe = str(task_id) + "__" + design_name.replace("/", "_").replace(" ", "_")[:200]
    out_csv = out_dir / f"{safe}.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        w.writeheader()
        w.writerow(row)
    print(f"Wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
