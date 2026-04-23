#!/usr/bin/env python3
"""
Thesis-style KDE plots for AlphaFold 3 (merged complex) metrics vs MPNN temperature T.

Reads *_merged_6a95_metrics.json under --metrics-root, joins T from manifest CSV
(af3_fold_folder column), bins T into Low/Med/High categories, and saves a 2x2 figure.

Metrics (from merged metrics JSON):
  - pLDDT: alphafold_server_atom_plddt_mean
  - pTM:   alphafold_server_summary_confidences.ptm
  - ipTM:  summary iptm if present, else max numeric in chain_pair_iptm
  - PAE:   alphafold_server_pae_mean (Å; lower is sharper / more confident)

Example (soluble MPNN uses T=0.4 / 0.5 / 0.8 in the manifest, not 0.1):
  python plot_af3_kde_metrics.py \\
    --manifest data/inputs/colabfold_top200_ranked_cys_native_match_af3_15apr2026_manifest.csv \\
    --metrics-root output/alphafold_server \\
    --standard-three-t \\
    --output figures/af3_metrics_kde.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PALETTE = {"Low T": "#2ca02c", "Med T": "#d62728", "High T": "#1f77b4"}
ORDER = ["Low T", "Med T", "High T"]


def _flatten_numeric_nested(x) -> list[float]:
    out: list[float] = []
    if x is None:
        return out
    if isinstance(x, (int, float)):
        out.append(float(x))
        return out
    if isinstance(x, list):
        for el in x:
            out.extend(_flatten_numeric_nested(el))
    return out


def extract_row_from_metrics_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (json.JSONDecodeError, OSError):
        return None

    conf = data.get("alphafold_server_summary_confidences") or {}
    iptm = conf.get("iptm")
    if iptm is None:
        nums = _flatten_numeric_nested(conf.get("chain_pair_iptm"))
        iptm = max(nums) if nums else None

    ptm = conf.get("ptm")
    plddt = data.get("alphafold_server_atom_plddt_mean")
    pae = data.get("alphafold_server_pae_mean")

    fold_dir = path.parent.name
    return {
        "metrics_json": str(path),
        "af3_fold_folder": fold_dir,
        "pLDDT": plddt,
        "pTM": ptm,
        "ipTM": iptm,
        "PAE_mean": pae,
    }


def load_manifest_t(manifest_path: Path) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    if "af3_fold_folder" not in df.columns or "T" not in df.columns:
        raise SystemExit("Manifest must contain columns: af3_fold_folder, T")
    sub = df[["af3_fold_folder", "T"]].copy()
    sub["T"] = pd.to_numeric(sub["T"], errors="coerce")
    sub = sub.dropna(subset=["af3_fold_folder", "T"])
    # If duplicates, keep first
    sub = sub.drop_duplicates(subset=["af3_fold_folder"], keep="first")
    return sub


def assign_temperature_bin(
    t: float,
    low_max: float,
    med_max: float,
) -> str | None:
    """Bins: (-inf, low_max] -> Low T; (low_max, med_max] -> Med T; (med_max, inf) -> High T."""
    if pd.isna(t):
        return None
    if t <= low_max:
        return "Low T"
    if t <= med_max:
        return "Med T"
    return "High T"


def parse_t_category_map(spec: str) -> list[tuple[float, str]]:
    """
    Parse e.g. '0.4=Low T,0.5=Med T,0.8=High T' (also accepts ':' as separator).
    Maps exact MPNN T values to legend labels — use this when you did not use 0.35/0.65 cutoffs.
    """
    out: list[tuple[float, str]] = []
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        sep = "=" if "=" in part else (":" if ":" in part else None)
        if sep is None:
            raise SystemExit(f"Invalid --map-t fragment (need T=Label): {part!r}")
        a, b = part.split(sep, 1)
        out.append((float(a.strip()), b.strip()))
    if not out:
        raise SystemExit("--map-t is empty")
    return out


def assign_temperature_exact(t: float, mappings: list[tuple[float, str]]) -> str | None:
    if pd.isna(t):
        return None
    tf = float(t)
    for tv, lab in mappings:
        if abs(tf - tv) <= 1e-5 * max(1.0, abs(tv)):
            return lab
    return None


def palette_for_categories(categories: list[str]) -> dict[str, str]:
    """Known Low/Med/High colors; extra labels get husl."""
    cats = list(categories)
    base = {c: PALETTE[c] for c in cats if c in PALETTE}
    extra = [c for c in cats if c not in base]
    if extra:
        fill = sns.color_palette("husl", n_colors=len(extra))
        base.update({c: fill[i] for i, c in enumerate(extra)})
    return {c: base[c] for c in cats}


def collect_metrics(metrics_root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(metrics_root.rglob("*_merged_6a95_metrics.json")):
        r = extract_row_from_metrics_json(p)
        if r is not None:
            rows.append(r)
    if not rows:
        raise SystemExit(f"No *_merged_6a95_metrics.json under {metrics_root}")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="AF3 merged-metrics KDE plots vs MPNN T.")
    ap.add_argument("--manifest", type=Path, required=True, help="CSV with af3_fold_folder,T")
    ap.add_argument(
        "--metrics-root",
        type=Path,
        default=Path("output/alphafold_server"),
        help="Root to search for *_merged_6a95_metrics.json",
    )
    ap.add_argument("--output", type=Path, default=Path("figures/af3_metrics_kde.pdf"))
    ap.add_argument(
        "--wt-json",
        type=Path,
        default=None,
        help="Optional *_merged_6a95_metrics.json for WT vertical reference lines",
    )
    ap.add_argument(
        "--low-max",
        type=float,
        default=0.35,
        help="Upper edge of Low T bin (inclusive)",
    )
    ap.add_argument(
        "--med-max",
        type=float,
        default=0.65,
        help="Upper edge of Med T bin (inclusive); above -> High T",
    )
    ap.add_argument(
        "--map-t",
        type=str,
        default=None,
        metavar="SPEC",
        help=(
            "Optional exact T→label map, e.g. '0.4=Low T,0.5=Med T,0.8=High T'. "
            "Overrides --low-max/--med-max. Use the MPNN T values from your manifest, not bin edges."
        ),
    )
    ap.add_argument(
        "--standard-three-t",
        action="store_true",
        help=(
            "Soluble MPNN three-temperature map: T=0.4→Low T (green), 0.5→Med T (red), "
            "0.8→High T (blue). Matches top-200 cohorts (0.4 historical CSV; 0.5/0.8 soluble jobs). "
            "Same as --map-t '0.4=Low T,0.5=Med T,0.8=High T'. For T=0.1 low-T runs, pass --map-t instead."
        ),
    )
    ap.add_argument(
        "--keep-unmapped-t",
        action="store_true",
        help=(
            "Keep folds that have *_merged_6a95_metrics.json on disk but no matching T row in the "
            "manifest (assign category 'Unmapped (no manifest T)'). Default is to drop them after KDE merge."
        ),
    )
    args = ap.parse_args()

    if args.standard_three_t and args.map_t:
        raise SystemExit("Use either --standard-three-t or --map-t, not both.")
    if args.standard_three_t:
        args.map_t = "0.4=Low T,0.5=Med T,0.8=High T"

    sns.set_theme(style="whitegrid", context="talk", font_scale=0.9)
    df_m = collect_metrics(args.metrics_root.resolve())
    man = load_manifest_t(args.manifest.resolve())
    df = df_m.merge(man, on="af3_fold_folder", how="left")

    if args.map_t:
        tmap = parse_t_category_map(args.map_t)
        df["Category"] = df["T"].apply(lambda x: assign_temperature_exact(x, tmap))
    else:
        df["Category"] = df["T"].apply(lambda x: assign_temperature_bin(x, args.low_max, args.med_max))
    if args.keep_unmapped_t:
        has_any_metric = df[["pLDDT", "pTM", "ipTM", "PAE_mean"]].notna().any(axis=1)
        unmapped = df["Category"].isna() & has_any_metric
        df.loc[unmapped, "Category"] = "Unmapped (no manifest T)"
    df = df.dropna(subset=["Category"])
    for col in ["pLDDT", "pTM", "ipTM", "PAE_mean"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df.dropna(subset=["pLDDT", "pTM", "ipTM", "PAE_mean"], how="all").empty:
        raise SystemExit("No rows with any numeric metric after merge; check manifest fold names.")

    plot_df = df

    n_cat = plot_df["Category"].nunique()
    if n_cat < 2:
        print(
            f"Warning: only {n_cat} temperature category/categories in merged data — "
            "KDE will show a single hue. Add AF3 merges for other T values, or check manifest T.",
            file=sys.stderr,
        )

    wt_vals = None
    if args.wt_json and args.wt_json.is_file():
        wt = extract_row_from_metrics_json(args.wt_json.resolve())
        if wt:
            wt_vals = {
                "pLDDT": wt.get("pLDDT"),
                "pTM": wt.get("pTM"),
                "ipTM": wt.get("ipTM"),
                "PAE_mean": wt.get("PAE_mean"),
            }

    metrics = [
        ("pLDDT", "pLDDT (mean, merged)"),
        ("pTM", "pTM"),
        ("ipTM", "ipTM (summary or chain-pair max)"),
        ("PAE_mean", "PAE mean (Å)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes_flat = axes.flatten()

    for ax, (col, title) in zip(axes_flat, metrics):
        sub = plot_df.dropna(subset=[col])
        if len(sub) < 2:
            ax.set_title(f"{title}\n(insufficient data)")
            continue
        hue_order = [c for c in ORDER if c in sub["Category"].unique()]
        if not hue_order:
            hue_order = sorted(sub["Category"].unique(), key=str)
        pal = palette_for_categories(hue_order)
        try:
            sns.kdeplot(
                data=sub,
                x=col,
                hue="Category",
                hue_order=hue_order,
                palette=pal,
                fill=True,
                alpha=0.35,
                common_norm=False,
                ax=ax,
                warn_singular=False,
            )
        except Exception as e:
            ax.set_title(f"{title}\n(KDE failed: {e})")
            continue

        if wt_vals and wt_vals.get(col) is not None:
            ax.axvline(float(wt_vals[col]), color="black", linestyle="--", linewidth=1.2, label="WT")
        h, l = ax.get_legend_handles_labels()
        if h:
            ax.legend(h, l, fontsize=8)

        ax.set_title(f"Density: {title}")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")

    if args.map_t:
        sub = f"exact T map: {args.map_t}"
    else:
        sub = f"bin edges (not MPNN run temps): Low T: T≤{args.low_max}, Med: T≤{args.med_max}, High: T>{args.med_max}"
    plt.suptitle(f"AF3 merged-complex metrics by MPNN temperature — {sub}", fontsize=11, y=1.02)
    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", dpi=300)
    n_any = plot_df[["pLDDT", "pTM", "ipTM", "PAE_mean"]].notna().any(axis=1).sum()
    print(f"Wrote {args.output.resolve()} ({n_any} designs with ≥1 metric; KDE uses non-null points per panel).")


if __name__ == "__main__":
    main()
