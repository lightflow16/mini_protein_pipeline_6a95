#!/usr/bin/env python3
"""
Build an enhanced ColabFold manifest CSV for AlphaFold Server folds under a date folder.

- Maps ``sr_no_chunk`` to fold directories (``*_<sr_no_chunk>_toxin_only`` or legacy
  ``fold_YYYY_MM_DD_HH_MM`` via job_request sequence match).
- Reads global pLDDT from each ``*_model_{0..4}.cif`` (_ma_qa_metric_global.metric_value).
- Optional **disulfide-loop** pLDDT: for each native pair span (default ``13–26``, ``20–40``, ``25–54``,
  ``42–52``), reports ``loop_<lo>_<hi>_plddt_mean`` and ``loop_<lo>_<hi>_plddt_min`` on the best
  global-pLDDT model, using ``*_full_data_N.json`` ``atom_plddts`` (or CIF B-factors).
- Multi-gate merge eligibility (when disulfide loops are computed): primary global pLDDT
  (``--plddt-threshold``, default 90), worst-of-loop minima (``--min-worst-loop-plddt``, default 72),
  and optional relaxed path (``--enable-relaxed-merge``: 88 / 75). See manifest columns
  ``merge_gate_*``. If loops are disabled, only the global gate applies.
- max_plddt_model: ``Model 0``..``Model 4`` if gates pass, else ``Reject``.
- Optionally runs ``align_toxin_cif_to_6a95_native_site.py`` on the best model and
  extracts cysteine SG–SG disulfide pairs (same logic as ``cys_sg_distance_table.py``).

IST timestamps: fold job time parsed from folder name / job_request (treated as UTC)
then converted to Asia/Kolkata; merge time is wall-clock when merge runs (IST).

Usage:
  python build_colabfold_af3_manifest.py \\
    --input-csv data/inputs/colabfold_top200_ranked_cys_native_match.csv \\
    --af3-root output/alphafold_server/15apr2026 \\
    --output-csv data/inputs/colabfold_top200_ranked_cys_native_match_af3_15apr2026_manifest.csv

  # Skip running merge (only fill from existing *_merged_6a95_metrics.json):
  python build_colabfold_af3_manifest.py ... --skip-merge
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None  # type: ignore

try:
    from Bio.PDB import MMCIFParser, Structure
except ImportError as e:
    print("Requires biopython: pip install biopython", file=sys.stderr)
    raise SystemExit(1) from e


IST = ZoneInfo("Asia/Kolkata") if ZoneInfo else None
UTC = ZoneInfo("UTC") if ZoneInfo else None

PLDDT_THRESHOLD = 90.0
MIN_WORST_LOOP_PLDDT_DEFAULT = 72.0
RELAXED_GLOBAL_PLDDT_DEFAULT = 88.0
RELAXED_MIN_WORST_LOOP_PLDDT_DEFAULT = 75.0
SCRIPT_DIR = Path(__file__).resolve().parent
ALIGN_SCRIPT = SCRIPT_DIR / "align_toxin_cif_to_6a95_native_site.py"

# Native toxin disulfide spans (1-based inclusive) for loop pLDDT reporting.
DEFAULT_DISULFIDE_LOOP_PAIRS: tuple[tuple[int, int], ...] = (
    (13, 26),
    (20, 40),
    (25, 54),
    (42, 52),
)


def parse_disulfide_loop_pairs(s: str) -> list[tuple[int, int]] | None:
    """
    Parse ``'13-26,20-40,25-54,42-52'`` into sorted inclusive residue spans.
    Commas separate spans; each span is ``low-high`` (hyphen).
    """
    s = (s or "").strip()
    if not s:
        return None
    out: list[tuple[int, int]] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+)\s*-\s*(\d+)$", part)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        lo, hi = (a, b) if a <= b else (b, a)
        out.append((lo, hi))
    return out if out else None


def compute_loop_plddt_metrics_batch(
    cif_path: Path,
    model_idx: int,
    chain_id: str,
    pairs: list[tuple[int, int]],
) -> dict[tuple[int, int], tuple[float | None, float | None]]:
    """
    One mmCIF parse and one pLDDT vector; mean atom pLDDT and min per-residue mean for each
    inclusive span [lo, hi]. Keys in the returned dict are canonical (lo, hi) with lo <= hi.
    """
    if not pairs:
        return {}
    p = MMCIFParser(QUIET=True)
    s = p.get_structure(cif_path.stem, str(cif_path))
    atoms = list(s[0].get_atoms())

    apl: list[float] | None = None
    fd = cif_path.parent / f"{cif_path.parent.name}_full_data_{model_idx}.json"
    if fd.is_file():
        try:
            raw = json.loads(fd.read_text())
            apl_raw = raw.get("atom_plddts")
            if isinstance(apl_raw, list) and len(apl_raw) == len(atoms):
                apl = [float(x) for x in apl_raw]
        except (json.JSONDecodeError, TypeError, ValueError):
            apl = None
    if apl is None:
        apl = [float(a.bfactor) for a in atoms]

    results: dict[tuple[int, int], tuple[float | None, float | None]] = {}
    for lo, hi in pairs:
        rl, rh = min(lo, hi), max(lo, hi)
        per_atom_loop: list[float] = []
        per_res: dict[int, list[float]] = defaultdict(list)
        for ai, atom in enumerate(atoms):
            res = atom.get_parent()
            ch = res.get_parent()
            if ch.id != chain_id:
                continue
            if res.id[0] != " ":
                continue
            seqn = int(res.id[1])
            if not (rl <= seqn <= rh):
                continue
            val = apl[ai]
            per_atom_loop.append(val)
            per_res[seqn].append(val)

        if not per_atom_loop:
            results[(rl, rh)] = (None, None)
            continue
        mean_all = float(np.mean(per_atom_loop))
        res_means = [float(np.mean(per_res[k])) for k in sorted(per_res)]
        min_res = float(min(res_means)) if res_means else None
        results[(rl, rh)] = (mean_all, min_res)

    return results


def _parse_global_plddt_from_cif(cif_path: Path) -> float | None:
    """Read AlphaFold 3 mmCIF global pLDDT from _ma_qa_metric_global.metric_value."""
    text = cif_path.read_text(errors="replace")
    # Prefer the global row: appears after name global pLDDT in loop
    m = re.search(
        r"_ma_qa_metric_global\.metric_value\s+([\d.]+)",
        text,
    )
    if not m:
        return None
    return float(m.group(1))


def _parse_fold_timestamp_utc(folder_name: str, fold_dir: Path) -> datetime | None:
    """
    Infer AF3 server fold completion/request time as naive UTC from folder name or job_request.
    """
    m = re.match(
        r"^fold_(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(.+)_toxin_only$",
        folder_name,
    )
    if m:
        y, mo, d, h, mi, _chunk = m.groups()
        return datetime(int(y), int(mo), int(d), int(h), int(mi), 0)

    m2 = re.match(r"^fold_(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})$", folder_name)
    if m2:
        y, mo, d, h, mi = m2.groups()
        return datetime(int(y), int(mo), int(d), int(h), int(mi), 0)

    jr = next(fold_dir.glob("*_job_request.json"), None)
    if jr and jr.is_file():
        try:
            data = json.loads(jr.read_text())
            if isinstance(data, list) and data:
                name = data[0].get("name") or ""
                # e.g. "2026-04-16_09:31 - 48_026 Toxin Only" or "2026-04-15_21:47"
                m3 = re.search(r"(\d{4})-(\d{2})-(\d{2})_(\d{2}):(\d{2})", name)
                if m3:
                    y, mo, d, h, mi = m3.groups()
                    return datetime(int(y), int(mo), int(d), int(h), int(mi), 0)
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    return None


def naive_utc_to_ist_str(dt: datetime | None) -> str:
    if dt is None:
        return ""
    if IST is None or UTC is None:
        return dt.strftime("%Y-%m-%d %H:%M:%S IST (naive)")
    aware = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt
    return aware.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def posix_ts_to_ist_str(ts: float) -> str:
    if IST is None or UTC is None:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S (local)")
    return datetime.fromtimestamp(ts, tz=UTC).astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def now_ist_str() -> str:
    if IST is None:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S (local)")
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def extract_sr_chunk_from_folder_name(folder_name: str) -> str | None:
    m = re.match(
        r"^fold_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_(.+)_toxin_only$",
        folder_name,
    )
    if m:
        return m.group(1)
    return None


def discover_fold_dirs(af3_root: Path) -> list[Path]:
    out: list[Path] = []
    if not af3_root.is_dir():
        return out
    for p in sorted(af3_root.iterdir()):
        if not p.is_dir():
            continue
        if list(p.glob("*_model_0.cif")):
            out.append(p)
    return out


def build_chunk_to_fold(fold_dirs: list[Path], rows: list[dict]) -> dict[str, Path]:
    """Map sr_no_chunk -> fold directory path (prefer non-_v2, newest by name)."""
    seq_by_chunk = {r["sr_no_chunk"].strip(): r["MPNN_sequence"].strip() for r in rows}
    candidates: dict[str, list[Path]] = {}

    for fd in fold_dirs:
        name = fd.name
        ch = extract_sr_chunk_from_folder_name(name)
        if ch:
            candidates.setdefault(ch, []).append(fd)
        else:
            jr = next(fd.glob("*_job_request.json"), None)
            if not jr or not jr.is_file():
                continue
            try:
                data = json.loads(jr.read_text())
                seq = None
                if isinstance(data, list) and data:
                    pc = data[0].get("sequences", [{}])[0].get("proteinChain", {})
                    seq = pc.get("sequence")
                if not seq:
                    continue
                for ck, s in seq_by_chunk.items():
                    if s == seq:
                        candidates.setdefault(ck, []).append(fd)
                        break
            except (json.JSONDecodeError, KeyError, TypeError, IndexError):
                continue

    chosen: dict[str, Path] = {}
    for ch, paths in candidates.items():
        # Prefer folder name without _v2 suffix; else lexicographically last (often newest)
        def sort_key(p: Path) -> tuple[int, str]:
            bad = 1 if "_v2" in p.name or p.name.endswith("_v2") else 0
            return (bad, p.name)

        paths_sorted = sorted(paths, key=sort_key)
        chosen[ch] = paths_sorted[-1]
    return chosen


def sg_atoms_cys(
    structure: Structure.Structure, chain_filter: str | None, model_id: int = 0
) -> list[tuple[str, int, np.ndarray]]:
    """(label, seqnum, coord) for each CYS SG."""
    model = structure[model_id]
    out: list[tuple[str, int, np.ndarray]] = []
    for chain in model:
        cid = chain.id
        if chain_filter is not None and cid != chain_filter:
            continue
        for res in chain:
            if res.id[0] != " ":
                continue
            if res.get_resname() != "CYS":
                continue
            if "SG" not in res:
                continue
            _het, seqnum, icode = res.id
            ic = icode.strip() or ""
            label = f"{cid}:{seqnum}{ic}"
            coord = np.array(res["SG"].get_coord(), dtype=float)
            out.append((label, int(seqnum), coord))
    return out


def four_disulfide_pairs_clean(
    cif_path: Path, chain: str = "A", tight: float = 2.5, loose: float = 3.0
) -> list[tuple[str, float]]:
    """Up to 4 (residue_pair_str, distance_A)."""
    p = MMCIFParser(QUIET=True)
    s = p.get_structure(cif_path.stem, str(cif_path))
    pairs = sg_atoms_cys(s, chain)
    if len(pairs) < 2:
        return []

    labels_nums = [(lab, num, c) for lab, num, c in pairs]
    n = len(labels_nums)
    dist_m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(labels_nums[i][2] - labels_nums[j][2]))
            dist_m[i, j] = dist_m[j, i] = d

    edges: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = dist_m[i, j]
            if d <= tight:
                edges.append((d, i, j))
    edges.sort(key=lambda x: x[0])

    if len(edges) < 4:
        seen_e = {(min(a, b), max(a, b)) for _, a, b in edges}
        for i in range(n):
            for j in range(i + 1, n):
                d = dist_m[i, j]
                if tight < d <= loose and (min(i, j), max(i, j)) not in seen_e:
                    edges.append((d, i, j))
                    seen_e.add((min(i, j), max(i, j)))
        edges.sort(key=lambda x: x[0])

    used: set[int] = set()
    picked: list[tuple[int, int, float]] = []
    for d, i, j in edges:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        picked.append((i, j, d))
        if len(picked) >= 4:
            break

    result: list[tuple[str, float]] = []
    for i, j, d in picked[:4]:
        ni, nj = labels_nums[i][1], labels_nums[j][1]
        lo, hi = sorted((ni, nj))
        result.append((f"{lo}-{hi}", d))
    return result


def run_merge(
    toxin_cif: Path,
    out_pdb: Path,
    metrics_json: Path,
    cache_dir: Path,
) -> tuple[bool, str]:
    """Run align_toxin_cif_to_6a95_native_site.py; return (ok, stderr_snippet)."""
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ALIGN_SCRIPT),
        "--toxin-cif",
        str(toxin_cif),
        "--cache-dir",
        str(cache_dir),
        "-o",
        str(out_pdb),
        "--metrics-out",
        str(metrics_json),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            return False, (r.stderr or r.stdout or "")[:500]
        return True, ""
    except Exception as e:
        return False, str(e)


def read_merge_metrics(metrics_path: Path) -> dict[str, str]:
    if not metrics_path.is_file():
        return {}
    try:
        m = json.loads(metrics_path.read_text())
    except json.JSONDecodeError:
        return {}

    def fmt_num(x, nd: int = 4) -> str:
        if x is None or x == "":
            return ""
        try:
            return f"{float(x):.{nd}f}"
        except (TypeError, ValueError):
            return str(x)

    return {
        "merge_rmsd_to_native_chain_B": fmt_num(m.get("toxin_ca_rmsd_vs_native_chain_B_after_align")),
        "merge_interface_rmsd_ca_A": fmt_num(m.get("pseudo_dockq_irms_interface_ca_A")),
        "merge_dockq_score": fmt_num(m.get("pseudo_dockq_score")),
    }


@dataclass
class FoldCache:
    folder_name: str = ""
    af3_timestamp_ist: str = ""
    af3_status: str = "pending"
    model_plddt: list[float | None] = field(default_factory=lambda: [None] * 5)
    max_plddt_model: str = ""
    best_model_idx: int | None = None
    best_cif: Path | None = None
    disulf_loop_pairs_defined: str = ""
    loop_13_26_plddt_mean: str = ""
    loop_13_26_plddt_min: str = ""
    loop_20_40_plddt_mean: str = ""
    loop_20_40_plddt_min: str = ""
    loop_25_54_plddt_mean: str = ""
    loop_25_54_plddt_min: str = ""
    loop_42_52_plddt_mean: str = ""
    loop_42_52_plddt_min: str = ""
    worst_loop_plddt: str = ""
    merge_gate_passed: str = ""
    merge_gate_path: str = ""
    merge_gate_detail: str = ""
    ss_pairs: list[tuple[str, float]] = field(default_factory=list)
    merge_metrics: dict[str, str] = field(default_factory=dict)
    fold_merge_timestamp_ist: str = ""
    fold_merge_status: str = "pending"


def _clear_disulf_loop_fields(fc: FoldCache) -> None:
    fc.disulf_loop_pairs_defined = ""
    fc.loop_13_26_plddt_mean = ""
    fc.loop_13_26_plddt_min = ""
    fc.loop_20_40_plddt_mean = ""
    fc.loop_20_40_plddt_min = ""
    fc.loop_25_54_plddt_mean = ""
    fc.loop_25_54_plddt_min = ""
    fc.loop_42_52_plddt_mean = ""
    fc.loop_42_52_plddt_min = ""


def fill_disulf_loop_plddt_fields(
    fc: FoldCache,
    *,
    chain_id: str,
    pairs: list[tuple[int, int]],
) -> None:
    """Set disulfide-loop pLDDT columns for the best global-pLDDT model."""
    _clear_disulf_loop_fields(fc)
    if not pairs:
        return
    fc.disulf_loop_pairs_defined = ",".join(f"{a}-{b}" for a, b in pairs)
    if fc.best_cif is None or fc.best_model_idx is None:
        return

    batch = compute_loop_plddt_metrics_batch(fc.best_cif, fc.best_model_idx, chain_id, pairs)
    assign = {
        (13, 26): ("loop_13_26_plddt_mean", "loop_13_26_plddt_min"),
        (20, 40): ("loop_20_40_plddt_mean", "loop_20_40_plddt_min"),
        (25, 54): ("loop_25_54_plddt_mean", "loop_25_54_plddt_min"),
        (42, 52): ("loop_42_52_plddt_mean", "loop_42_52_plddt_min"),
    }
    for key, (m, n) in batch.items():
        names = assign.get(key)
        if not names:
            continue
        mean_attr, min_attr = names
        setattr(fc, mean_attr, f"{m:.2f}" if m is not None else "")
        setattr(fc, min_attr, f"{n:.2f}" if n is not None else "")


_LOOP_MIN_ATTRS = (
    "loop_13_26_plddt_min",
    "loop_20_40_plddt_min",
    "loop_25_54_plddt_min",
    "loop_42_52_plddt_min",
)


def worst_loop_plddt_from_fc(fc: FoldCache) -> float | None:
    """Minimum of the four per-loop minima (weakest residue across disulfide spans)."""
    vals: list[float] = []
    for attr in _LOOP_MIN_ATTRS:
        s = (getattr(fc, attr, "") or "").strip()
        if not s:
            return None
        try:
            vals.append(float(s))
        except ValueError:
            return None
    return min(vals) if vals else None


def evaluate_merge_eligibility(
    global_best: float,
    worst_loop: float | None,
    *,
    use_loop_gate: bool,
    plddt_threshold: float,
    min_worst_loop: float,
    enable_relaxed_merge: bool,
    relaxed_global: float,
    relaxed_min_worst: float,
) -> tuple[bool, str, str]:
    """
    Multi-gate merge eligibility.

    - Without loop gate: pass iff global_best >= plddt_threshold (legacy).
    - With loop gate: strict pass iff global >= plddt_threshold and worst_loop >= min_worst_loop.
      If --enable-relaxed-merge, also pass iff global >= relaxed_global and worst_loop >= relaxed_min_worst
      (balanced expansion: default 88 / 75).

    Returns (eligible, path, detail). path is strict | relaxed | global_only | "".
    detail is empty on pass, else a short failure reason.
    """
    if not use_loop_gate:
        if global_best >= plddt_threshold:
            return True, "global_only", ""
        return False, "", f"global_best {global_best:.2f} < {plddt_threshold}"

    if worst_loop is None:
        return False, "", "loop_metrics_incomplete"

    strict = (global_best >= plddt_threshold) and (worst_loop >= min_worst_loop)
    if strict:
        return True, "strict", ""

    if enable_relaxed_merge:
        relaxed_ok = (global_best >= relaxed_global) and (worst_loop >= relaxed_min_worst)
        if relaxed_ok:
            return True, "relaxed", ""

    msg = (
        f"strict needs global>={plddt_threshold} and worst_loop>={min_worst_loop}; "
        f"got global={global_best:.2f}, worst_loop={worst_loop:.2f}"
    )
    if enable_relaxed_merge:
        msg += (
            f". Relaxed not met (need global>={relaxed_global}, "
            f"worst_loop>={relaxed_min_worst})"
        )
    return False, "", msg


def process_fold(
    chunk: str,
    fold_dir: Path,
    *,
    run_merge_flag: bool,
    cache_dir: Path,
    plddt_threshold: float,
    force_merge: bool = False,
    disulfide_loop_pairs: list[tuple[int, int]] | None = None,
    toxin_chain: str = "A",
    min_worst_loop_plddt: float = MIN_WORST_LOOP_PLDDT_DEFAULT,
    enable_relaxed_merge: bool = False,
    relaxed_global_plddt: float = RELAXED_GLOBAL_PLDDT_DEFAULT,
    relaxed_min_worst_loop_plddt: float = RELAXED_MIN_WORST_LOOP_PLDDT_DEFAULT,
) -> FoldCache:
    fc = FoldCache()
    fc.folder_name = fold_dir.name
    fc.af3_status = "done"
    naive_t = _parse_fold_timestamp_utc(fold_dir.name, fold_dir)
    fc.af3_timestamp_ist = naive_utc_to_ist_str(naive_t)

    prefix = None
    cifs = sorted(fold_dir.glob("*_model_[0-4].cif"))
    if not cifs:
        fc.af3_status = "missing_models"
        return fc
    # Infer basename prefix from first model file
    m0 = fold_dir / f"{fold_dir.name}_model_0.cif"
    if m0.is_file():
        prefix = fold_dir.name
    else:
        stem = cifs[0].stem
        prefix = re.sub(r"_model_\d+$", "", stem)

    plddts: list[float | None] = []
    for k in range(5):
        cif = fold_dir / f"{prefix}_model_{k}.cif"
        if not cif.is_file():
            plddts.append(None)
        else:
            plddts.append(_parse_global_plddt_from_cif(cif))
    fc.model_plddt = plddts

    valid = [(i, v) for i, v in enumerate(plddts) if v is not None]
    if not valid:
        fc.max_plddt_model = "Reject"
        fc.fold_merge_status = "skipped_no_plddt"
        return fc

    best_i, best_v = max(valid, key=lambda x: x[1])
    fc.best_model_idx = best_i
    fc.best_cif = fold_dir / f"{prefix}_model_{best_i}.cif"
    if not fc.best_cif.is_file():
        return fc

    if disulfide_loop_pairs:
        fill_disulf_loop_plddt_fields(fc, chain_id=toxin_chain, pairs=disulfide_loop_pairs)

    use_loop_gate = bool(disulfide_loop_pairs)
    worst = worst_loop_plddt_from_fc(fc) if use_loop_gate else None
    fc.worst_loop_plddt = f"{worst:.2f}" if worst is not None else ""

    eligible, path, detail = evaluate_merge_eligibility(
        best_v,
        worst,
        use_loop_gate=use_loop_gate,
        plddt_threshold=plddt_threshold,
        min_worst_loop=min_worst_loop_plddt,
        enable_relaxed_merge=enable_relaxed_merge,
        relaxed_global=relaxed_global_plddt,
        relaxed_min_worst=relaxed_min_worst_loop_plddt,
    )
    fc.merge_gate_passed = "yes" if eligible else "no"
    fc.merge_gate_path = path if eligible else ""
    fc.merge_gate_detail = "" if eligible else detail

    if not eligible:
        fc.max_plddt_model = "Reject"
        fc.fold_merge_status = "skipped_reject_merge_gates"
        fc.ss_pairs = []
        return fc

    fc.max_plddt_model = f"Model {best_i}"
    fc.ss_pairs = four_disulfide_pairs_clean(fc.best_cif)

    stem = fc.best_cif.stem
    out_pdb = fold_dir / f"{stem}_merged_6a95_AB.pdb"
    metrics_json = fold_dir / f"{stem}_merged_6a95_metrics.json"

    if metrics_json.is_file() and not force_merge:
        fc.merge_metrics = read_merge_metrics(metrics_json)
        fc.fold_merge_status = "done"
        fc.fold_merge_timestamp_ist = posix_ts_to_ist_str(metrics_json.stat().st_mtime)
    elif run_merge_flag:
        ok, err = run_merge(fc.best_cif, out_pdb, metrics_json, cache_dir)
        if ok and metrics_json.is_file():
            fc.merge_metrics = read_merge_metrics(metrics_json)
            fc.fold_merge_status = "done"
            fc.fold_merge_timestamp_ist = now_ist_str()
        else:
            fc.fold_merge_status = f"merge_failed:{err[:200]}"
    else:
        fc.fold_merge_status = "pending_merge"

    return fc


MANIFEST_EXTRA_COLUMNS = [
    "af3_fold_folder",
    "disulf_loop_pairs_defined",
    "loop_13_26_plddt_mean",
    "loop_13_26_plddt_min",
    "loop_20_40_plddt_mean",
    "loop_20_40_plddt_min",
    "loop_25_54_plddt_mean",
    "loop_25_54_plddt_min",
    "loop_42_52_plddt_mean",
    "loop_42_52_plddt_min",
    "worst_loop_plddt",
    "merge_gate_passed",
    "merge_gate_path",
    "merge_gate_detail",
    "max_plddt_model",
    "model_0_plDDT",
    "model_1_plDDT",
    "model_2_plDDT",
    "model_3_plDDT",
    "model_4_plDDT",
    "merge_rmsd_to_native_chain_B",
    "merge_interface_rmsd_ca_A",
    "merge_dockq_score",
    "ss_bond_1_pair",
    "ss_bond_1_distance_A",
    "ss_bond_2_pair",
    "ss_bond_2_distance_A",
    "ss_bond_3_pair",
    "ss_bond_3_distance_A",
    "ss_bond_4_pair",
    "ss_bond_4_distance_A",
    "fold_merge_timestamp_IST",
    "fold_merge_status",
    "alphafold3_timestamp_IST",
    "alphafold3_status",
]


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[3]  # .../004_MPNN
    ap.add_argument("--input-csv", type=Path, default=root / "data/inputs/colabfold_top200_ranked_cys_native_match.csv")
    ap.add_argument("--af3-root", type=Path, default=root / "output/alphafold_server/15apr2026")
    ap.add_argument(
        "--output-csv",
        type=Path,
        default=root / "data/inputs/colabfold_top200_ranked_cys_native_match_af3_15apr2026_manifest.csv",
    )
    ap.add_argument("--cache-dir", type=Path, default=root / ".cache_structures")
    ap.add_argument("--skip-merge", action="store_true", help="Do not run align script; only read existing metrics")
    ap.add_argument(
        "--force-merge",
        action="store_true",
        help="Re-run align_toxin_cif_to_6a95_native_site.py even when *_merged_6a95_metrics.json already exists.",
    )
    ap.add_argument(
        "--plddt-threshold",
        type=float,
        default=PLDDT_THRESHOLD,
        help=f"Primary global gate: best-model pLDDT must be >= this for strict merge (default {PLDDT_THRESHOLD}).",
    )
    ap.add_argument(
        "--min-worst-loop-plddt",
        type=float,
        default=MIN_WORST_LOOP_PLDDT_DEFAULT,
        help=f"With disulfide loops computed: min of loop_*_plddt_min must be >= this (default {MIN_WORST_LOOP_PLDDT_DEFAULT}).",
    )
    ap.add_argument(
        "--enable-relaxed-merge",
        action="store_true",
        help="Allow alternate merge path: global >= --relaxed-plddt-threshold and worst_loop >= "
        f"--relaxed-min-worst-loop-plddt (default {RELAXED_GLOBAL_PLDDT_DEFAULT}/{RELAXED_MIN_WORST_LOOP_PLDDT_DEFAULT}).",
    )
    ap.add_argument(
        "--relaxed-plddt-threshold",
        type=float,
        default=RELAXED_GLOBAL_PLDDT_DEFAULT,
        help=f"Relaxed global pLDDT floor when --enable-relaxed-merge is set (default {RELAXED_GLOBAL_PLDDT_DEFAULT}).",
    )
    ap.add_argument(
        "--relaxed-min-worst-loop-plddt",
        type=float,
        default=RELAXED_MIN_WORST_LOOP_PLDDT_DEFAULT,
        help=f"Relaxed worst-loop floor when --enable-relaxed-merge is set (default {RELAXED_MIN_WORST_LOOP_PLDDT_DEFAULT}).",
    )
    ap.add_argument(
        "--disulfide-loop-pairs",
        type=str,
        default="13-26,20-40,25-54,42-52",
        help="Comma-separated inclusive residue spans (e.g. 13-26,20-40,25-54,42-52) for loop pLDDT. "
        "Use empty, none, off, or false to disable.",
    )
    ap.add_argument(
        "--toxin-chain",
        type=str,
        default="A",
        help="mmCIF chain id for the single-chain toxin (default A).",
    )
    args = ap.parse_args()

    if not args.input_csv.is_file():
        print(f"Missing input: {args.input_csv}", file=sys.stderr)
        return 1
    if not ALIGN_SCRIPT.is_file():
        print(f"Missing align script: {ALIGN_SCRIPT}", file=sys.stderr)
        return 1

    with args.input_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fieldnames_in = list(rows[0].keys()) if rows else []

    fold_dirs = discover_fold_dirs(args.af3_root)
    chunk_to_fold = build_chunk_to_fold(fold_dirs, rows)

    dlp = (args.disulfide_loop_pairs or "").strip()
    if dlp.lower() in ("none", "off", "false"):
        dlp = ""
    disulfide_loop_pairs = parse_disulfide_loop_pairs(dlp) if dlp else None
    if dlp and disulfide_loop_pairs is None:
        print(
            f"Invalid --disulfide-loop-pairs {args.disulfide_loop_pairs!r}; "
            "expected e.g. 13-26,20-40,25-54,42-52",
            file=sys.stderr,
        )
        return 1
    if disulfide_loop_pairs:
        canon = set(DEFAULT_DISULFIDE_LOOP_PAIRS)
        bad = [p for p in disulfide_loop_pairs if p not in canon]
        if bad:
            print(
                "Each span in --disulfide-loop-pairs must be one of the native disulfide ranges "
                f"{sorted(canon)} (unrecognized: {bad})",
                file=sys.stderr,
            )
            return 1

    cache: dict[str, FoldCache] = {}
    for chunk in sorted(chunk_to_fold.keys()):
        cache[chunk] = process_fold(
            chunk,
            chunk_to_fold[chunk],
            run_merge_flag=not args.skip_merge,
            cache_dir=args.cache_dir,
            plddt_threshold=float(args.plddt_threshold),
            force_merge=bool(args.force_merge),
            disulfide_loop_pairs=disulfide_loop_pairs,
            toxin_chain=str(args.toxin_chain).strip() or "A",
            min_worst_loop_plddt=float(args.min_worst_loop_plddt),
            enable_relaxed_merge=bool(args.enable_relaxed_merge),
            relaxed_global_plddt=float(args.relaxed_plddt_threshold),
            relaxed_min_worst_loop_plddt=float(args.relaxed_min_worst_loop_plddt),
        )

    out_fields = MANIFEST_EXTRA_COLUMNS + fieldnames_in
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    with args.output_csv.open("w", newline="", encoding="utf-8") as fout:
        w = csv.DictWriter(fout, fieldnames=out_fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            chunk = row["sr_no_chunk"].strip()
            fc = cache.get(chunk)
            extra: dict[str, str] = {c: "" for c in MANIFEST_EXTRA_COLUMNS}
            if fc:
                extra["af3_fold_folder"] = fc.folder_name
                extra["disulf_loop_pairs_defined"] = fc.disulf_loop_pairs_defined
                extra["loop_13_26_plddt_mean"] = fc.loop_13_26_plddt_mean
                extra["loop_13_26_plddt_min"] = fc.loop_13_26_plddt_min
                extra["loop_20_40_plddt_mean"] = fc.loop_20_40_plddt_mean
                extra["loop_20_40_plddt_min"] = fc.loop_20_40_plddt_min
                extra["loop_25_54_plddt_mean"] = fc.loop_25_54_plddt_mean
                extra["loop_25_54_plddt_min"] = fc.loop_25_54_plddt_min
                extra["loop_42_52_plddt_mean"] = fc.loop_42_52_plddt_mean
                extra["loop_42_52_plddt_min"] = fc.loop_42_52_plddt_min
                extra["worst_loop_plddt"] = fc.worst_loop_plddt
                extra["merge_gate_passed"] = fc.merge_gate_passed
                extra["merge_gate_path"] = fc.merge_gate_path
                extra["merge_gate_detail"] = fc.merge_gate_detail
                extra["max_plddt_model"] = fc.max_plddt_model
                for k in range(5):
                    v = fc.model_plddt[k]
                    extra[f"model_{k}_plDDT"] = f"{v:.2f}" if v is not None else ""
                for mk, mv in fc.merge_metrics.items():
                    extra[mk] = str(mv) if mv != "" else ""
                for bi in range(4):
                    if bi < len(fc.ss_pairs):
                        pr, d = fc.ss_pairs[bi]
                        extra[f"ss_bond_{bi + 1}_pair"] = pr
                        extra[f"ss_bond_{bi + 1}_distance_A"] = f"{d:.3f}"
                extra["fold_merge_timestamp_IST"] = fc.fold_merge_timestamp_ist
                extra["fold_merge_status"] = fc.fold_merge_status
                extra["alphafold3_timestamp_IST"] = fc.af3_timestamp_ist
                extra["alphafold3_status"] = fc.af3_status
            else:
                extra["alphafold3_status"] = "no_fold_folder"
                extra["fold_merge_status"] = "skipped_no_fold"
                extra["max_plddt_model"] = ""

            merged_row = {**extra, **row}
            w.writerow(merged_row)

    print(f"Wrote {args.output_csv} ({len(rows)} rows, {len(chunk_to_fold)} folds mapped)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
