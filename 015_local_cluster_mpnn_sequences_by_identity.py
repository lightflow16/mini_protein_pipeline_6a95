#!/usr/bin/env python3
"""
Cluster ProteinMPNN sequences by pairwise sequence identity at multiple thresholds.

Accepts two input modes (can be mixed freely):
  1. Raw MPNN run directories  -- same format as dedupe_mpnn_runs.py
  2. Pre-built CSV files       -- reads MPNN_sequence (or --sequence-col) + T column

Computes a full pairwise % identity matrix (no alignment needed for fixed-length designs)
and reports cluster size distributions at each requested threshold.  Analysis runs
globally (all temperatures combined) and per-temperature group.

Intended for exploration / diversity characterisation, NOT for downstream filtering.

Usage
-----
# From raw run dirs
python3 cluster_mpnn_sequences_by_identity.py \\
  -o output/reports/similarity_analysis \\
  --thresholds 60 90 95 99 100 \\
  --chain-separator / --chain-index 1 \\
  /scratch/.../run004_20260331_0112 \\
  /scratch/.../6a95_strip_temp03_20260331_003015

# From manifest CSVs (e.g. top200 selections per temperature)
python3 cluster_mpnn_sequences_by_identity.py \\
  -o output/reports/similarity_analysis/top200_three_T \\
  --csv data/inputs/colabfold_top200_soluble_three_t_af3_16apr2026_manifest.csv \\
  --thresholds 60 90 95 99 100

# Mix: CSV for T=0.4, run dirs for T=0.5 and T=0.8
python3 cluster_mpnn_sequences_by_identity.py \\
  -o output/reports/sim_mixed \\
  --csv data/inputs/colabfold_top200_ranked_cys_native_match.csv \\
  /scratch/.../T05_chunks/* \\
  /scratch/.../T08_chunks/*

Outputs (all written under <output-prefix>/)
-------------------------------------------
  similarity_cluster_report.csv     - one row per sequence; cluster_id at each threshold
  similarity_threshold_summary.csv  - cluster statistics per (threshold x T-group)
  pairwise_identity_histogram.png   - distribution of all pairwise identities
  cluster_count_vs_threshold.png    - n_clusters vs threshold, curves per T-group
  cluster_size_violin.png           - cluster size distribution per threshold / T-group

Dependencies
------------
  numpy, pandas, matplotlib  (all standard in the pipeline conda env)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants / compiled regexes
# ---------------------------------------------------------------------------
SCORE_RE = re.compile(r"score=([\d.eE+-]+)")
T_RE = re.compile(r"T=([\d.]+)", re.IGNORECASE)
MAX_SEQUENCES_FOR_FULL_MATRIX = 10_000   # warn + optional subsample above this

# ---------------------------------------------------------------------------
# Sequence loading (mirrored from dedupe_mpnn_runs.py for HPC-bundle portability)
# ---------------------------------------------------------------------------

def _load_csv_sequences(run_dir: Path) -> List[Dict[str, Any]]:
    """Load rows from metrics_per_sequence.csv if present."""
    p = run_dir / "metrics_per_sequence.csv"
    if not p.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with p.open(newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            seq = (row.get("sequence") or "").strip()
            if not seq:
                continue
            sc = row.get("score")
            try:
                score = float(sc) if sc not in (None, "") else None
            except ValueError:
                score = None
            rows.append(
                {
                    "sequence": seq,
                    "score": score,
                    "source": str(run_dir.name),
                    "header": row.get("header", "")[:300],
                }
            )
    return rows


def _parse_fa(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    lines = path.read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line.startswith(">"):
            i += 1
            continue
        seq = lines[i + 1].strip() if i + 1 < len(lines) else ""
        m = SCORE_RE.search(line)
        score = float(m.group(1)) if m else None
        rows.append(
            {
                "sequence": seq,
                "score": score,
                "source": path.parent.name,
                "header": line[1:300],
            }
        )
        i += 2
    return rows


def _load_fa_sequences(run_dir: Path) -> List[Dict[str, Any]]:
    """All *.fa under run_dir (recursive)."""
    out: List[Dict[str, Any]] = []
    for fa in sorted(run_dir.rglob("*.fa")):
        out.extend(_parse_fa(fa))
    return out


def extract_chain(seq: str, separator: str, index: int) -> str:
    if separator not in seq:
        return seq
    parts = seq.split(separator)
    if 0 <= index < len(parts):
        return parts[index].strip()
    return seq


def parse_temperature(header: str) -> Optional[str]:
    """Return T value as string (e.g. '0.5') or None if not found."""
    m = T_RE.search(header or "")
    return m.group(1) if m else None


def _load_csv_manifest(
    csv_path: Path,
    sequence_col: str = "MPNN_sequence",
    score_col: str = "score",
    t_col: str = "T",
) -> List[Dict[str, Any]]:
    """
    Load sequences from a pre-built manifest CSV (e.g. colabfold_top200_*.csv).

    Falls back gracefully when optional columns are absent.
    """
    df = pd.read_csv(csv_path)
    if sequence_col not in df.columns:
        # Try common alternatives
        for alt in ("sequence", "MPNN_seq", "Sequence"):
            if alt in df.columns:
                sequence_col = alt
                break
        else:
            raise SystemExit(
                f"CSV {csv_path}: no sequence column found "
                f"(tried '{sequence_col}', 'sequence', 'MPNN_seq'). "
                f"Use --sequence-col to specify it."
            )
    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        seq = str(row.get(sequence_col, "") or "").strip()
        if not seq:
            continue
        sc = row.get(score_col)
        try:
            score: Optional[float] = float(sc) if sc not in (None, "", float("nan")) else None
        except (ValueError, TypeError):
            score = None
        t_val = row.get(t_col)
        temperature: Optional[str] = str(t_val) if t_val not in (None, "", float("nan")) else None
        rows.append(
            {
                "sequence": seq,
                "score": score,
                "source": csv_path.name,
                "header": "",
                "temperature": temperature,
            }
        )
    return rows

# ---------------------------------------------------------------------------
# Load and deduplicate (100 % exact) before similarity analysis
# ---------------------------------------------------------------------------

def load_all_sequences(
    run_dirs: List[Path],
    separator: str,
    chain_index: int,
    csv_paths: Optional[List[Path]] = None,
    sequence_col: str = "MPNN_sequence",
) -> pd.DataFrame:
    """
    Load sequences from every run dir and/or CSV manifest, extract the target chain
    (for run-dir rows), strip exact duplicates (keeping best score), and return a
    DataFrame with columns: sequence, score, source_run, temperature, raw_sequence.

    csv_paths rows are assumed to already contain the chain-B sequence directly
    (no chain extraction applied).
    """
    seen: Dict[str, Dict[str, Any]] = {}

    def _upsert(key: str, score: Optional[float], source: str,
                temperature: Optional[str], raw: str) -> None:
        if key not in seen:
            seen[key] = {
                "sequence": key,
                "score": score,
                "source_run": source,
                "temperature": temperature,
                "raw_sequence": raw,
            }
        else:
            s0 = seen[key].get("score")
            if s0 is not None and score is not None and score < s0:
                seen[key]["score"] = score
                seen[key]["source_run"] = source
                seen[key]["temperature"] = temperature

    # --- CSV manifest inputs (no chain extraction) ---
    for csv_path in (csv_paths or []):
        csv_path = csv_path.resolve()
        if not csv_path.is_file():
            print(f"WARN: CSV not found: {csv_path}", file=sys.stderr)
            continue
        rows = _load_csv_manifest(csv_path, sequence_col=sequence_col)
        print(f"  CSV {csv_path.name}: {len(rows)} rows")
        for row in rows:
            key = row["sequence"]
            if not key:
                continue
            _upsert(key, row["score"], row["source"], row["temperature"], key)

    # --- Raw run-dir inputs ---
    for run_dir in run_dirs:
        run_dir = run_dir.resolve()
        if not run_dir.is_dir():
            print(f"WARN: not a directory: {run_dir}", file=sys.stderr)
            continue
        rows = _load_csv_sequences(run_dir)
        if not rows:
            rows = _load_fa_sequences(run_dir)
        if not rows:
            print(f"WARN: no sequences found in {run_dir}", file=sys.stderr)
            continue

        for row in rows:
            raw = row["sequence"]
            key = extract_chain(raw, separator, chain_index) if separator else raw
            if not key:
                continue
            _upsert(key, row["score"], row["source"],
                    parse_temperature(row.get("header", "")), raw)

    if not seen:
        raise SystemExit("No sequences loaded from any run directory. Aborting.")

    df = pd.DataFrame(list(seen.values()))
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.sort_values("score", ascending=True, na_position="last").reset_index(drop=True)
    return df

# ---------------------------------------------------------------------------
# Pairwise identity matrix
# ---------------------------------------------------------------------------

def build_identity_matrix(sequences: List[str]) -> np.ndarray:
    """
    Compute N x N pairwise % identity matrix for a list of fixed-length sequences.

    For variable-length sequences the shorter sequence length is used as denominator
    (ungapped identity), so shorter sequences can only match if every residue matches.

    Returns float32 ndarray with values in [0, 100].
    """
    n = len(sequences)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)

    # Encode as integer array: shape (N, L_max)
    max_len = max(len(s) for s in sequences)
    # Use 0 as gap/padding sentinel; amino acids are 1-26
    arr = np.zeros((n, max_len), dtype=np.uint8)
    lengths = np.zeros(n, dtype=np.int32)
    for i, seq in enumerate(sequences):
        for j, aa in enumerate(seq):
            arr[i, j] = ord(aa)
        lengths[i] = len(seq)

    # Compute matches: broadcast comparison, shape (N, N, L)
    # Chunked to avoid OOM on large libraries
    chunk = 500
    mat = np.zeros((n, n), dtype=np.float32)
    for i_start in range(0, n, chunk):
        i_end = min(i_start + chunk, n)
        block_i = arr[i_start:i_end]          # (ci, L)
        for j_start in range(0, n, chunk):
            j_end = min(j_start + chunk, n)
            block_j = arr[j_start:j_end]      # (cj, L)
            # matches[ci, cj] = count of identical positions
            matches = np.sum(
                block_i[:, np.newaxis, :] == block_j[np.newaxis, :, :],
                axis=2,
                dtype=np.int32,
            )
            # denominator: min of the two sequence lengths
            len_i = lengths[i_start:i_end]    # (ci,)
            len_j = lengths[j_start:j_end]    # (cj,)
            denom = np.minimum(
                len_i[:, np.newaxis],
                len_j[np.newaxis, :],
            ).astype(np.float32)
            denom = np.where(denom == 0, 1.0, denom)
            mat[i_start:i_end, j_start:j_end] = matches / denom * 100.0

    return mat

# ---------------------------------------------------------------------------
# Greedy clustering (CD-HIT style)
# ---------------------------------------------------------------------------

def greedy_cluster(identity_matrix: np.ndarray, threshold: float) -> np.ndarray:
    """
    Greedy single-linkage clustering against the first representative at each cluster.

    Sequences are assumed to be pre-sorted (best first).  The first sequence
    starts cluster 0; each subsequent sequence joins the first existing cluster
    whose representative has identity >= threshold with it.

    Returns integer array cluster_ids of length N (0-based cluster indices).
    """
    n = len(identity_matrix)
    cluster_ids = np.full(n, -1, dtype=np.int32)
    representative_indices: List[int] = []

    for i in range(n):
        assigned = False
        for rep_idx in representative_indices:
            if identity_matrix[i, rep_idx] >= threshold:
                cluster_ids[i] = cluster_ids[rep_idx]
                assigned = True
                break
        if not assigned:
            cluster_ids[i] = len(representative_indices)
            representative_indices.append(i)

    return cluster_ids

# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def cluster_summary(cluster_ids: np.ndarray, label: str, threshold: float) -> Dict[str, Any]:
    if len(cluster_ids) == 0:
        return {
            "threshold": threshold,
            "temperature_group": label,
            "n_sequences": 0,
            "n_clusters": 0,
            "mean_cluster_size": float("nan"),
            "median_cluster_size": float("nan"),
            "max_cluster_size": 0,
            "singleton_count": 0,
        }
    sizes = np.bincount(cluster_ids)
    return {
        "threshold": threshold,
        "temperature_group": label,
        "n_sequences": int(len(cluster_ids)),
        "n_clusters": int(len(sizes)),
        "mean_cluster_size": float(np.mean(sizes)),
        "median_cluster_size": float(np.median(sizes)),
        "max_cluster_size": int(np.max(sizes)),
        "singleton_count": int(np.sum(sizes == 1)),
    }

# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_pairwise_histogram(
    identity_matrix: np.ndarray,
    out_path: Path,
    title: str = "Pairwise sequence identity distribution",
) -> None:
    """Histogram of all upper-triangle pairwise identities."""
    n = len(identity_matrix)
    if n < 2:
        print("WARN: fewer than 2 sequences — skipping histogram.", file=sys.stderr)
        return
    idx = np.triu_indices(n, k=1)
    vals = identity_matrix[idx]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(vals, bins=50, edgecolor="white", linewidth=0.4)
    ax.axvline(60, color="tab:orange", linestyle="--", linewidth=1.2, label="60 %")
    ax.axvline(90, color="tab:red", linestyle="--", linewidth=1.2, label="90 %")
    ax.axvline(95, color="tab:purple", linestyle="--", linewidth=1.2, label="95 %")
    ax.axvline(99, color="tab:brown", linestyle="--", linewidth=1.2, label="99 %")
    ax.set_xlabel("Pairwise % identity")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend(fontsize=8, title="Thresholds")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_cluster_count_vs_threshold(
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Line plot: n_clusters vs threshold, one curve per temperature group."""
    fig, ax = plt.subplots(figsize=(7, 4))
    groups = summary_df["temperature_group"].unique()
    for grp in sorted(groups):
        sub = summary_df[summary_df["temperature_group"] == grp].sort_values("threshold")
        ax.plot(sub["threshold"], sub["n_clusters"], marker="o", label=str(grp))
    ax.set_xlabel("Identity threshold (%)")
    ax.set_ylabel("Number of clusters")
    ax.set_title("Cluster count vs identity threshold")
    ax.legend(title="Temperature group", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_cluster_size_violin(
    cluster_report: pd.DataFrame,
    thresholds: List[float],
    out_path: Path,
) -> None:
    """
    Violin / box plot of cluster sizes per threshold, faceted by temperature group.
    Falls back to a bar plot if there are too few points for a violin.
    """
    groups = sorted(cluster_report["temperature_group"].dropna().unique())
    n_groups = len(groups)
    n_thresh = len(thresholds)

    fig, axes = plt.subplots(
        1, n_groups,
        figsize=(max(4 * n_groups, 6), 5),
        sharey=False,
        squeeze=False,
    )

    for col_idx, grp in enumerate(groups):
        ax = axes[0, col_idx]
        sub = cluster_report[cluster_report["temperature_group"] == grp]
        data_per_thresh: List[np.ndarray] = []
        labels = []
        for thr in thresholds:
            col = f"cluster_{int(thr)}"
            if col not in sub.columns:
                data_per_thresh.append(np.array([]))
                labels.append(str(thr))
                continue
            sizes = sub[col].value_counts().values.astype(float)
            data_per_thresh.append(sizes)
            labels.append(f"{int(thr)}%")

        # Use violin if enough points, else bar (mean cluster size)
        can_violin = all(len(d) >= 3 for d in data_per_thresh)
        if can_violin:
            parts = ax.violinplot(
                data_per_thresh,
                positions=range(n_thresh),
                showmedians=True,
                showextrema=True,
            )
            for pc in parts.get("bodies", []):
                pc.set_alpha(0.7)
        else:
            means = [float(np.mean(d)) if len(d) else 0 for d in data_per_thresh]
            ax.bar(range(n_thresh), means)

        ax.set_xticks(range(n_thresh))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Cluster size")
        ax.set_title(f"T = {grp}")

    fig.suptitle("Cluster size distribution per threshold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "run_dirs",
        nargs="*",
        type=Path,
        help="Raw MPNN run dirs (contain metrics_per_sequence.csv or *.fa files)",
    )
    ap.add_argument(
        "--csv",
        dest="csv_paths",
        nargs="+",
        type=Path,
        default=[],
        metavar="CSV",
        help=(
            "One or more pre-built manifest CSVs (e.g. colabfold_top200_*.csv). "
            "Reads MPNN_sequence (or --sequence-col) and T columns directly — "
            "no chain extraction applied."
        ),
    )
    ap.add_argument(
        "--sequence-col",
        default="MPNN_sequence",
        metavar="COL",
        help="Column name for sequences in --csv inputs (default: MPNN_sequence)",
    )
    ap.add_argument(
        "-o", "--output-prefix",
        type=Path,
        required=True,
        help="Output directory / prefix.  All files written under this path.",
    )
    ap.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[60.0, 90.0, 95.0, 99.0, 100.0],
        metavar="PCT",
        help="Identity thresholds in %% (default: 60 90 95 99 100)",
    )
    ap.add_argument(
        "--chain-separator",
        default="/",
        help="MPNN multimer separator for chain extraction (default: /)",
    )
    ap.add_argument(
        "--chain-index",
        type=int,
        default=1,
        help="0-based chain index after split (default 1 = chain B)",
    )
    ap.add_argument(
        "--max-for-matrix",
        type=int,
        default=MAX_SEQUENCES_FOR_FULL_MATRIX,
        help=f"Max sequences before warning / subsampling (default: {MAX_SEQUENCES_FOR_FULL_MATRIX})",
    )
    ap.add_argument(
        "--subsample",
        type=int,
        default=None,
        metavar="N",
        help="If set, randomly subsample to N sequences before building the matrix",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for subsampling (default: 42)",
    )
    args = ap.parse_args()

    thresholds: List[float] = sorted(set(args.thresholds))
    out_dir = Path(str(args.output_prefix))
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.run_dirs and not args.csv_paths:
        ap.error("Provide at least one run directory or --csv file.")

    # ------------------------------------------------------------------
    # 1. Load sequences
    # ------------------------------------------------------------------
    print("Loading sequences …")
    df = load_all_sequences(
        args.run_dirs,
        args.chain_separator,
        args.chain_index,
        csv_paths=args.csv_paths,
        sequence_col=args.sequence_col,
    )
    print(f"  {len(df)} unique sequences loaded (exact dedup applied).")

    # Temperature group column — 'unknown' when T not found in header
    df["temperature_group"] = df["temperature"].fillna("unknown")

    # ------------------------------------------------------------------
    # 2. Optional subsample
    # ------------------------------------------------------------------
    if len(df) > args.max_for_matrix:
        print(
            f"WARN: {len(df)} sequences exceeds --max-for-matrix={args.max_for_matrix}.",
            file=sys.stderr,
        )
    if args.subsample is not None and args.subsample < len(df):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(df), size=args.subsample, replace=False)
        df = df.iloc[np.sort(idx)].reset_index(drop=True)
        print(f"  Subsampled to {len(df)} sequences (seed={args.seed}).")

    sequences: List[str] = df["sequence"].tolist()

    # ------------------------------------------------------------------
    # 3. Build pairwise identity matrix
    # ------------------------------------------------------------------
    print(f"Building {len(sequences)} x {len(sequences)} pairwise identity matrix …")
    identity_matrix = build_identity_matrix(sequences)
    print("  Done.")

    # ------------------------------------------------------------------
    # 4. Greedy clustering per threshold, per group
    # ------------------------------------------------------------------
    t_groups: List[str] = sorted(df["temperature_group"].unique().tolist())
    all_groups = ["ALL"] + t_groups

    cluster_cols: Dict[str, np.ndarray] = {}  # maps threshold_label -> cluster_ids (len N)
    per_group_cluster_cols: Dict[Tuple[str, float], np.ndarray] = {}
    summary_rows: List[Dict[str, Any]] = []

    print("Clustering …")
    for thr in thresholds:
        col_label = f"cluster_{int(thr)}"
        print(f"  Threshold {thr:.0f}% — global …", end=" ", flush=True)

        # Global clustering (all sequences)
        cids_global = greedy_cluster(identity_matrix, thr)
        cluster_cols[col_label] = cids_global
        summary_rows.append(cluster_summary(cids_global, "ALL", thr))
        print(f"{len(np.unique(cids_global))} clusters")

        # Per-temperature group clustering (uses sub-matrix)
        for grp in t_groups:
            mask = df["temperature_group"].values == grp
            idx_grp = np.where(mask)[0]
            if len(idx_grp) < 2:
                cids_grp = np.zeros(len(idx_grp), dtype=np.int32)
            else:
                sub_mat = identity_matrix[np.ix_(idx_grp, idx_grp)]
                cids_grp = greedy_cluster(sub_mat, thr)
            per_group_cluster_cols[(grp, thr)] = (idx_grp, cids_grp)
            summary_rows.append(cluster_summary(cids_grp, grp, thr))

    # ------------------------------------------------------------------
    # 5. Build cluster report DataFrame
    # ------------------------------------------------------------------
    report_df = df[["sequence", "score", "temperature_group", "source_run"]].copy()
    for thr in thresholds:
        col_label = f"cluster_{int(thr)}"
        report_df[col_label] = cluster_cols[col_label]

    report_csv = out_dir / "similarity_cluster_report.csv"
    report_df.to_csv(report_csv, index=False)
    print(f"\nWrote cluster report: {report_csv}")

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "similarity_threshold_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Wrote threshold summary: {summary_csv}")

    # Print summary table to stdout
    print("\n" + "=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)

    # ------------------------------------------------------------------
    # 6. Plots
    # ------------------------------------------------------------------
    print("\nGenerating plots …")

    # 6a. Pairwise identity histogram (global)
    plot_pairwise_histogram(
        identity_matrix,
        out_dir / "pairwise_identity_histogram.png",
        title=f"Pairwise sequence identity distribution  (n={len(sequences)})",
    )

    # Per-temperature histograms
    for grp in t_groups:
        mask = df["temperature_group"].values == grp
        idx_grp = np.where(mask)[0]
        if len(idx_grp) < 2:
            continue
        sub_mat = identity_matrix[np.ix_(idx_grp, idx_grp)]
        plot_pairwise_histogram(
            sub_mat,
            out_dir / f"pairwise_identity_histogram_T{grp}.png",
            title=f"Pairwise identity  T={grp}  (n={len(idx_grp)})",
        )

    # 6b. Cluster count vs threshold
    plot_cluster_count_vs_threshold(
        summary_df,
        out_dir / "cluster_count_vs_threshold.png",
    )

    # 6c. Cluster size violin
    plot_cluster_size_violin(
        report_df,
        thresholds,
        out_dir / "cluster_size_violin.png",
    )

    # ------------------------------------------------------------------
    # 7. JSON summary
    # ------------------------------------------------------------------
    json_out = out_dir / "cluster_summary.json"
    json_summary = {
        "n_run_dirs_scanned": len(args.run_dirs),
        "n_unique_sequences": len(df),
        "thresholds": thresholds,
        "temperature_groups": t_groups,
        "per_threshold": {
            str(int(thr)): {
                "n_clusters_global": int(
                    summary_df.loc[
                        (summary_df["threshold"] == thr) & (summary_df["temperature_group"] == "ALL"),
                        "n_clusters",
                    ].values[0]
                )
            }
            for thr in thresholds
        },
        "outputs": {
            "cluster_report": str(report_csv),
            "threshold_summary": str(summary_csv),
        },
    }
    json_out.write_text(json.dumps(json_summary, indent=2))
    print(f"Wrote JSON summary: {json_out}")
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
