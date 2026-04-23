#!/usr/bin/env python3
"""
In-pipeline data writer: maintains a single comprehensive CSV as each step runs.

One row per design. Call from pipeline scripts at the end of each step.
Scales to 30k+ designs via chunked reads/writes.

Usage from pipeline scripts:
  python pipeline_data.py init    --csv $CSV --run-id run004 --contig "..." --hotspots "..."
  python pipeline_data.py rfd     --csv $CSV --run-id run004 --rfd-dir $RFD_OUTPUT_DIR
  python pipeline_data.py mpnn    --csv $CSV --run-id run004 --mpnn-dir $MPNN_OUTPUT --mpnn-subdir beta_designs_run_004
  python pipeline_data.py fold    --csv $CSV --run-id run004 --fold-dir $ROSE_OUTPUTS --fold-pipeline rosetta
  python pipeline_data.py validate --csv $CSV --run-id run004 --validation-dir $VAL_DIR
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

# Comprehensive schema: one row per design
COLUMNS = [
    "run_id", "design_id", "design_index",
    "pipeline_variant", "contig", "hotspots", "input_pdb", "num_designs",
    "rfd_pdb", "rfd_trb",
    "sequence", "mpnn_score", "mpnn_rank",
    "mpnn_model_name", "mpnn_mean_seq_recovery",
    "fold_pipeline", "fold_pdb", "plddt", "ptm", "iptm", "pae_mean", "pae_max",
    "validation_pass", "bsa", "n_contacts", "interface_delta", "total_score",
    "final_rank", "composite_score",
]


def _design_id(i: int, n: int = 30000) -> str:
    """design_00001 for 30k scale."""
    w = max(5, len(str(n)))
    return f"design_{i+1:0{w}d}"


def _ensure_csv(csv_path: Path, run_id: str, config: dict) -> None:
    """Create CSV with header if not exists. Append run config as first row (design_id=run_config)."""
    csv_path = Path(csv_path)
    if csv_path.exists():
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    config_row = {
        "run_id": run_id,
        "design_id": "_run_config",
        "design_index": "",
        "pipeline_variant": config.get("pipeline_variant", ""),
        "contig": config.get("contig", ""),
        "hotspots": config.get("hotspots", ""),
        "input_pdb": config.get("input_pdb", ""),
        "num_designs": str(config.get("num_designs", "")),
        **{c: "" for c in COLUMNS if c not in ["run_id", "design_id", "design_index", "pipeline_variant", "contig", "hotspots", "input_pdb", "num_designs"]},
    }
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerow({k: config_row.get(k, "") for k in COLUMNS})


def cmd_init(csv_path: Path, run_id: str, **config) -> None:
    """Create CSV with run config. RF Diffusion step will append design rows."""
    _ensure_csv(csv_path, run_id, config)


def _existing_design_indices(csv_path: Path) -> set:
    """Return set of design_index already in CSV (for idempotent appends)."""
    existing = set()
    if not csv_path.exists():
        return existing
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row.get("design_id") == "_run_config":
                continue
            try:
                existing.add(int(row.get("design_index", "")))
            except (ValueError, TypeError):
                pass
    return existing


def cmd_rfd(csv_path: Path, run_id: str, rfd_dir: str, input_pdb: str = "", contig: str = "", hotspots: str = "", num_designs: int = 0, pipeline_variant: str = "rf_mpnn_rosetta") -> None:
    """Append RF Diffusion design rows. Idempotent: only appends designs not already in CSV.
    Safe to run on job exit (trap) or when job is killed - saves partial results."""
    csv_path = Path(csv_path)
    rfd_dir = Path(rfd_dir)
    if not rfd_dir.exists():
        print(f"RFD dir not found: {rfd_dir}", file=sys.stderr)
        return

    existing = _existing_design_indices(csv_path)

    # Match run_004_0.pdb, run_004_1.pdb, ...
    pattern = re.compile(r"_(\d+)\.pdb$")
    designs = []
    for p in sorted(rfd_dir.glob("*.pdb")):
        if "traj" in p.name:
            continue
        m = pattern.search(p.name)
        if m:
            idx = int(m.group(1))
            if idx in existing:
                continue
            trb = rfd_dir / p.name.replace(".pdb", ".trb")
            designs.append({
                "run_id": run_id,
                "design_id": _design_id(idx, num_designs or 10000),
                "design_index": idx,
                "pipeline_variant": pipeline_variant,
                "contig": contig,
                "hotspots": hotspots,
                "input_pdb": input_pdb,
                "num_designs": str(num_designs or ""),
                "rfd_pdb": str(p.resolve()),
                "rfd_trb": str(trb.resolve()) if trb.exists() else "",
                **{c: "" for c in COLUMNS if c not in ["run_id", "design_id", "design_index", "pipeline_variant", "contig", "hotspots", "input_pdb", "num_designs", "rfd_pdb", "rfd_trb"]},
            })

    if not designs:
        if not existing:
            print("No RF Diffusion PDBs found.", file=sys.stderr)
        return

    _ensure_csv(csv_path, run_id, {"contig": contig, "hotspots": hotspots, "input_pdb": input_pdb, "num_designs": str(num_designs or len(designs) + len(existing)), "pipeline_variant": pipeline_variant})
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        for row in designs:
            w.writerow({k: str(row.get(k, "")) for k in COLUMNS})
    print(f"Appended {len(designs)} designs to {csv_path} (total in dir: {len(designs) + len(existing)})")


def _recalc_mpnn_ranks(rows: list) -> None:
    """Assign mpnn_rank 1=best (lowest score) among rows with mpnn_score set."""
    scored = []
    for i, row in enumerate(rows):
        if row.get("design_id") == "_run_config":
            continue
        if not (row.get("mpnn_score") or "").strip():
            continue
        try:
            s = float(row.get("mpnn_score") or "")
        except (ValueError, TypeError):
            continue
        scored.append((s, i))
    scored.sort(key=lambda x: x[0])
    rank_map = {row_idx: r for r, (_, row_idx) in enumerate(scored, 1)}
    for i, row in enumerate(rows):
        if row.get("design_id") == "_run_config":
            continue
        row["mpnn_rank"] = str(rank_map[i]) if i in rank_map else ""


def cmd_rfd_one(
    csv_path: Path,
    run_id: str,
    design_index: int,
    rfd_pdb: str,
    rfd_trb: str = "",
    input_pdb: str = "",
    contig: str = "",
    hotspots: str = "",
    num_designs: int = 0,
    pipeline_variant: str = "rf_mpnn_rosetta",
) -> None:
    """Append a single RF Diffusion design row (for per-design / interleaved pipelines)."""
    csv_path = Path(csv_path)
    p = Path(rfd_pdb)
    if not p.exists():
        print(f"rfd-one: PDB not found: {rfd_pdb}", file=sys.stderr)
        return
    trb_path = Path(rfd_trb) if rfd_trb else p.with_suffix(".trb")
    row = {
        "run_id": run_id,
        "design_id": _design_id(design_index, num_designs or max(10000, design_index + 1)),
        "design_index": design_index,
        "pipeline_variant": pipeline_variant,
        "contig": contig,
        "hotspots": hotspots,
        "input_pdb": input_pdb,
        "num_designs": str(num_designs or ""),
        "rfd_pdb": str(p.resolve()),
        "rfd_trb": str(trb_path.resolve()) if trb_path.exists() else "",
        **{c: "" for c in COLUMNS if c not in ["run_id", "design_id", "design_index", "pipeline_variant", "contig", "hotspots", "input_pdb", "num_designs", "rfd_pdb", "rfd_trb"]},
    }
    existing = _existing_design_indices(csv_path)
    if design_index in existing:
        print(f"rfd-one: design_index {design_index} already in CSV, skip append")
        return

    _ensure_csv(
        csv_path,
        run_id,
        {
            "contig": contig,
            "hotspots": hotspots,
            "input_pdb": input_pdb,
            "num_designs": str(num_designs),
            "pipeline_variant": pipeline_variant,
        },
    )
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writerow({k: str(row.get(k, "")) for k in COLUMNS})
    print(f"rfd-one: appended design_index={design_index} -> {csv_path}")


def _parse_best_from_fa(fa_path: Path) -> tuple:
    """Return (best_score, best_seq) from ProteinMPNN .fa."""
    best_score, best_seq = 999.0, ""
    with open(fa_path) as f:
        lines = f.readlines()
    for i in range(2, len(lines) - 1, 2):
        if i >= len(lines):
            break
        if not lines[i].startswith(">"):
            continue
        header, seq = lines[i].strip(), lines[i + 1].strip() if i + 1 < len(lines) else ""
        try:
            score = float(re.search(r"score=([\d.]+)", header).group(1))
        except (AttributeError, ValueError):
            continue
        if score < best_score:
            best_score, best_seq = score, seq
    return best_score, best_seq


def _parse_mpnn_fa_meta(fa_path: Path) -> tuple:
    """Return (model_name, mean_seq_recovery) from FASTA headers; empty string / empty if absent."""
    model_name = ""
    recoveries: list[float] = []
    with open(fa_path) as f:
        for line in f:
            line = line.strip()
            if not line.startswith(">"):
                continue
            body = line[1:]
            if "model_name=" in body:
                m = re.search(r"model_name=([^,\s]+)", body)
                if m:
                    model_name = m.group(1)
            if "seq_recovery=" in body and "T=" in body:
                rm = re.search(r"seq_recovery=([\d.eE+-]+)", body)
                if rm:
                    try:
                        recoveries.append(float(rm.group(1)))
                    except ValueError:
                        pass
    mean_rec = ""
    if recoveries:
        mean_rec = str(sum(recoveries) / len(recoveries))
    return model_name, mean_rec


def cmd_mpnn_one(csv_path: Path, run_id: str, design_index: int, fa_path: str) -> None:
    """Merge one MPNN .fa into the row with matching design_index; recalculate mpnn_rank."""
    csv_path = Path(csv_path)
    fa = Path(fa_path)
    if not fa.exists():
        print(f"mpnn-one: FASTA not found: {fa_path}", file=sys.stderr)
        return
    best_score, best_seq = _parse_best_from_fa(fa)
    if not best_seq:
        print(f"mpnn-one: no sequence parsed from {fa_path}", file=sys.stderr)
        return
    mpnn_model_name, mpnn_mean_seq_recovery = _parse_mpnn_fa_meta(fa)

    rows = []
    updated = False
    with open(csv_path) as f:
        r = csv.DictReader(f)
        cols = list(r.fieldnames or COLUMNS)
        for c in COLUMNS:
            if c not in cols:
                cols.append(c)
        for row in r:
            if row.get("design_id") == "_run_config":
                rows.append(row)
                continue
            try:
                idx = int(row.get("design_index", ""))
            except ValueError:
                rows.append(row)
                continue
            if idx == design_index:
                row["sequence"] = best_seq
                row["mpnn_score"] = str(best_score)
                if mpnn_model_name:
                    row["mpnn_model_name"] = mpnn_model_name
                if mpnn_mean_seq_recovery:
                    row["mpnn_mean_seq_recovery"] = mpnn_mean_seq_recovery
                updated = True
            rows.append(row)

    if not updated:
        new_row = {c: "" for c in COLUMNS}
        new_row["run_id"] = run_id
        new_row["design_id"] = _design_id(design_index, max(10000, design_index + 1))
        new_row["design_index"] = str(design_index)
        new_row["sequence"] = best_seq
        new_row["mpnn_score"] = str(best_score)
        new_row["mpnn_model_name"] = mpnn_model_name
        new_row["mpnn_mean_seq_recovery"] = mpnn_mean_seq_recovery
        rows.append(new_row)

    _recalc_mpnn_ranks(rows)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"mpnn-one: updated design_index={design_index} score={best_score} -> {csv_path}")


def cmd_mpnn(csv_path: Path, run_id: str, mpnn_dir: str, mpnn_subdir: str) -> None:
    """Merge MPNN results: sequence, mpnn_score, mpnn_rank. Updates existing rows by design_index."""
    csv_path = Path(csv_path)
    mpnn_base = Path(mpnn_dir) / mpnn_subdir
    if not mpnn_base.exists():
        mpnn_base = Path(mpnn_dir)
    fa_files = sorted(mpnn_base.rglob("*.fa"))
    if not fa_files:
        fa_files = sorted(Path(mpnn_dir).rglob("*.fa"))

    # Parse each .fa: get best (lowest) score sequence. Map file -> design_index from path (run_004_0 -> 0)
    pattern = re.compile(r"_(\d+)\.fa$|[/_](\d+)\.fa$")
    idx_pattern = re.compile(r"_(\d+)(?:\.|$)")
    mpnn_by_index = {}
    for fa_path in fa_files:
        m = pattern.search(str(fa_path)) or idx_pattern.search(fa_path.stem)
        idx = int(m.group(1)) if m else len(mpnn_by_index)
        best_score, best_seq = 999.0, ""
        with open(fa_path) as f:
            lines = f.readlines()
        for i in range(2, len(lines) - 1, 2):
            if not lines[i].startswith(">"):
                continue
            header, seq = lines[i].strip(), lines[i + 1].strip()
            try:
                score = float(re.search(r"score=([\d.]+)", header).group(1))
            except (AttributeError, ValueError):
                continue
            if score < best_score:
                best_score, best_seq = score, seq
        if best_seq:
            mpnn_by_index[idx] = {"sequence": best_seq, "mpnn_score": best_score}

    # Assign mpnn_rank: sort all by score, rank 1 = best
    if mpnn_by_index:
        ranked = sorted(mpnn_by_index.items(), key=lambda x: x[1]["mpnn_score"])
        for rank, (idx, d) in enumerate(ranked, 1):
            d["mpnn_rank"] = rank

    if not mpnn_by_index:
        print("No MPNN results found.", file=sys.stderr)
        return

    # Merge into CSV
    rows = []
    with open(csv_path) as f:
        r = csv.DictReader(f)
        cols = r.fieldnames or COLUMNS
        for row in r:
            if row.get("design_id") == "_run_config":
                rows.append(row)
                continue
            idx_s = row.get("design_index", "")
            try:
                idx = int(idx_s)
            except ValueError:
                rows.append(row)
                continue
            if idx in mpnn_by_index:
                row["sequence"] = mpnn_by_index[idx]["sequence"]
                row["mpnn_score"] = str(mpnn_by_index[idx]["mpnn_score"])
                row["mpnn_rank"] = str(mpnn_by_index[idx].get("mpnn_rank", ""))
            rows.append(row)

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Merged MPNN results for {len(mpnn_by_index)} designs into {csv_path}")


def cmd_fold(csv_path: Path, run_id: str, fold_dir: str, fold_pipeline: str = "rf_mpnn_rosetta", model_name: str = "model_5.crderr.pdb") -> None:
    """Merge folding results. Fold dir has design_01, design_02 (top 10 by MPNN rank).
    Match fold design_XX to row where mpnn_rank == XX.
    """
    csv_path = Path(csv_path)
    fold_dir = Path(fold_dir)
    if not fold_dir.exists():
        print(f"Fold dir not found: {fold_dir}", file=sys.stderr)
        return

    fold_by_rank = {}
    for d in sorted(fold_dir.iterdir()):
        if not d.is_dir() or not d.name.startswith("design_"):
            continue
        try:
            rank = int(re.search(r"\d+", d.name).group())
        except (AttributeError, ValueError):
            continue
        model = d / "model" / model_name
        if not model.exists():
            model = d / model_name
        if not model.exists():
            for p in d.glob("*.pdb"):
                if "rank_001" in p.name or "model_1" in p.name or "esmfold" in p.name:
                    model = p
                    break
        if not model or not model.exists():
            continue
        bf_sum, bf_n = 0.0, 0
        with open(model) as f:
            for line in f:
                if line.startswith(("ATOM", "HETATM")):
                    try:
                        bf_sum += float(line[60:66].strip())
                        bf_n += 1
                    except (ValueError, IndexError):
                        pass
        plddt = min(100, bf_sum / bf_n * 25) if bf_n and bf_sum > 0 else None
        fold_by_rank[rank] = {"fold_pdb": str(model.resolve()), "plddt": plddt}
        for j in d.glob("*.json"):
            try:
                data = json.loads(j.read_text())
                fold_by_rank[rank]["ptm"] = data.get("ptm") or data.get("pTM")
                fold_by_rank[rank]["iptm"] = data.get("iptm") or data.get("ipTM")
                fold_by_rank[rank]["pae_mean"] = data.get("mean_pae")
                fold_by_rank[rank]["pae_max"] = data.get("max_pae")
            except Exception:
                pass

    if not fold_by_rank:
        print("No fold results found.", file=sys.stderr)
        return

    rows = []
    with open(csv_path) as f:
        r = csv.DictReader(f)
        cols = r.fieldnames or COLUMNS
        for row in r:
            if row.get("design_id") == "_run_config":
                rows.append(row)
                continue
            try:
                rank = int(row.get("mpnn_rank", 0) or 0)
            except (ValueError, TypeError):
                rank = 0
            if rank in fold_by_rank:
                fd = fold_by_rank[rank]
                row["fold_pipeline"] = fold_pipeline
                row["fold_pdb"] = fd.get("fold_pdb", "")
                row["plddt"] = str(fd["plddt"]) if fd.get("plddt") is not None else ""
                row["ptm"] = str(fd["ptm"]) if fd.get("ptm") is not None else ""
                row["iptm"] = str(fd["iptm"]) if fd.get("iptm") is not None else ""
                row["pae_mean"] = str(fd["pae_mean"]) if fd.get("pae_mean") is not None else ""
                row["pae_max"] = str(fd["pae_max"]) if fd.get("pae_max") is not None else ""
            rows.append(row)

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Merged fold results for {len(fold_by_rank)} designs into {csv_path}")


def _normalize_design_id(did: str) -> str:
    """design_01, design_00001 -> design_01 for matching."""
    m = re.search(r"(\d+)", did)
    return f"design_{int(m.group(1)):02d}" if m else did


def cmd_validate(csv_path: Path, run_id: str, validation_dir: str) -> None:
    """Merge validation and binding energy. Reads validated_designs.csv, binding_energies.csv, final_ranked.csv."""
    csv_path = Path(csv_path)
    val_dir = Path(validation_dir)
    validated = {}
    if (val_dir / "validated_designs.csv").exists():
        with open(val_dir / "validated_designs.csv") as f:
            for row in csv.DictReader(f):
                did = row.get("design", "")
                validated[_normalize_design_id(did)] = row
    energies = {}
    if (val_dir / "binding_energies.csv").exists():
        with open(val_dir / "binding_energies.csv") as f:
            for row in csv.DictReader(f):
                did = row.get("design", "")
                energies[_normalize_design_id(did)] = row
    ranked = {}
    if (val_dir / "final_ranked.csv").exists():
        with open(val_dir / "final_ranked.csv") as f:
            for i, row in enumerate(csv.DictReader(f), 1):
                did = row.get("design", "")
                ranked[_normalize_design_id(did)] = {**row, "final_rank": i}

    rows = []
    with open(csv_path) as f:
        r = csv.DictReader(f)
        cols = r.fieldnames or COLUMNS
        for row in r:
            if row.get("design_id") == "_run_config":
                rows.append(row)
                continue
            did = row.get("design_id", "")
            did_norm = _normalize_design_id(did) if did else ""
            if did_norm in validated:
                v = validated[did_norm]
                row["validation_pass"] = str(v.get("pass", ""))
                row["bsa"] = str(v.get("bsa", ""))
                row["n_contacts"] = str(v.get("n_contacts", ""))
            if did_norm in energies:
                row["interface_delta"] = str(energies[did_norm].get("interface_delta", ""))
                row["total_score"] = str(energies[did_norm].get("total_score", ""))
            if did_norm in ranked:
                row["final_rank"] = str(ranked[did_norm].get("final_rank", ""))
                row["composite_score"] = str(ranked[did_norm].get("composite", ""))
            rows.append(row)

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n = sum(1 for d in [validated, energies, ranked] if d)
    print(f"Merged validation into {csv_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    init_p = sub.add_parser("init")
    init_p.add_argument("--csv", required=True)
    init_p.add_argument("--run-id", required=True)
    init_p.add_argument("--contig", default="")
    init_p.add_argument("--hotspots", default="")
    init_p.add_argument("--input-pdb", default="")
    init_p.add_argument("--num-designs", type=int, default=0)
    init_p.add_argument("--pipeline-variant", default="rf_mpnn_rosetta")

    rfd_p = sub.add_parser("rfd")
    rfd_p.add_argument("--csv", required=True)
    rfd_p.add_argument("--run-id", required=True)
    rfd_p.add_argument("--rfd-dir", required=True)
    rfd_p.add_argument("--input-pdb", default="")
    rfd_p.add_argument("--contig", default="")
    rfd_p.add_argument("--hotspots", default="")
    rfd_p.add_argument("--num-designs", type=int, default=0)
    rfd_p.add_argument("--pipeline-variant", default="rf_mpnn_rosetta")

    mpnn_p = sub.add_parser("mpnn")
    mpnn_p.add_argument("--csv", required=True)
    mpnn_p.add_argument("--run-id", required=True)
    mpnn_p.add_argument("--mpnn-dir", default=".")
    mpnn_p.add_argument("--mpnn-subdir", default="")

    rfd_one_p = sub.add_parser("rfd-one")
    rfd_one_p.add_argument("--csv", required=True)
    rfd_one_p.add_argument("--run-id", required=True)
    rfd_one_p.add_argument("--design-index", type=int, required=True)
    rfd_one_p.add_argument("--rfd-pdb", required=True)
    rfd_one_p.add_argument("--rfd-trb", default="")
    rfd_one_p.add_argument("--input-pdb", default="")
    rfd_one_p.add_argument("--contig", default="")
    rfd_one_p.add_argument("--hotspots", default="")
    rfd_one_p.add_argument("--num-designs", type=int, default=0)
    rfd_one_p.add_argument("--pipeline-variant", default="rf_mpnn_rosetta")

    mpnn_one_p = sub.add_parser("mpnn-one")
    mpnn_one_p.add_argument("--csv", required=True)
    mpnn_one_p.add_argument("--run-id", required=True)
    mpnn_one_p.add_argument("--design-index", type=int, required=True)
    mpnn_one_p.add_argument("--fa", dest="fa_path", required=True)

    fold_p = sub.add_parser("fold")
    fold_p.add_argument("--csv", required=True)
    fold_p.add_argument("--run-id", required=True)
    fold_p.add_argument("--fold-dir", required=True)
    fold_p.add_argument("--fold-pipeline", default="rf_mpnn_rosetta")
    fold_p.add_argument("--model-name", default="model_5.crderr.pdb")

    val_p = sub.add_parser("validate")
    val_p.add_argument("--csv", required=True)
    val_p.add_argument("--run-id", required=True)
    val_p.add_argument("--validation-dir", required=True)

    args = ap.parse_args()
    csv_path = Path(args.csv)

    if args.cmd == "init":
        cmd_init(csv_path, args.run_id, contig=args.contig, hotspots=args.hotspots, input_pdb=args.input_pdb, num_designs=args.num_designs, pipeline_variant=args.pipeline_variant)
    elif args.cmd == "rfd":
        cmd_rfd(csv_path, args.run_id, args.rfd_dir, args.input_pdb, args.contig, args.hotspots, args.num_designs, args.pipeline_variant)
    elif args.cmd == "mpnn":
        mpnn_dir = args.mpnn_dir or "."
        cmd_mpnn(csv_path, args.run_id, mpnn_dir, args.mpnn_subdir or "")
    elif args.cmd == "rfd-one":
        cmd_rfd_one(
            csv_path,
            args.run_id,
            args.design_index,
            args.rfd_pdb,
            args.rfd_trb,
            args.input_pdb,
            args.contig,
            args.hotspots,
            args.num_designs,
            args.pipeline_variant,
        )
    elif args.cmd == "mpnn-one":
        cmd_mpnn_one(csv_path, args.run_id, args.design_index, args.fa_path)
    elif args.cmd == "fold":
        cmd_fold(csv_path, args.run_id, args.fold_dir, args.fold_pipeline, args.model_name)
    elif args.cmd == "validate":
        cmd_validate(csv_path, args.run_id, args.validation_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
