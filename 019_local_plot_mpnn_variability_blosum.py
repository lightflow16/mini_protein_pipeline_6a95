#!/usr/bin/env python3
"""
Local runner: MPNN amino-acid variability + BLOSUM62 (diagonal average, notebook v2)
for ColabFold top-200 tables at T = 0.4, 0.5, 0.8.

Reuses logic from ``wip/notebooks/MPNN_Variability_Blosum_Score_v2.ipynb``.

Inputs (``REPO_ROOT/data/inputs/``):

  - **T=0.4:** ``colabfold_top200_ranked_cys_native_match.csv``
  - **T=0.5:** ``colabfold_top200_ranked_cys_native_match_soluble_260820_T05.csv``
  - **T=0.8:** ``colabfold_top200_ranked_cys_native_match_soluble_260823_T08.csv``

The three lists are independent top-200 draws (sequences do not overlap). Outputs compare
distributions and per-position variability across temperatures.

A separate figure variant ``*_with_native6a95.png`` overlays distances measured in the
deposited **6A95** PDB (chain B, SG–SG for residue pairs 13–26, 20–40, 25–54, 42–52). By
default the script looks for ``../003_HPC_RFDiffusion_Results/6A95.pdb`` relative to the
repo root; override with ``--native-pdb``. Values are written to
``native_6a95_chainB_sg_distances.csv``.

Optional AlphaFold 3 merge manifests (same ``data/inputs/`` folder) list SG–SG distances
for up to four near contacts per structure; the merge step can label pairs that are **not**
the native disulfides. Plots and ``cys_sg_sg_distances_long.csv`` **keep only** the four
intended chain-B pairs (1-based): 13–26, 20–40, 25–54, and 42–52. Other labels (e.g. 7–26,
9–26) are dropped. Rows without completed AF3 geometry are omitted.
Figures: ``violin_cys_sg_distance_by_temperature.png`` (native pairs pooled) and
``violin_cys_sg_distance_by_pair_and_temperature.png`` (one panel per native pair, only
pairs with at least one observation are drawn to avoid empty violins).

Usage:
  python3 plot_soluble_mpnn_variability_blosum_three_temperatures.py \\
    --repo-root /path/to/004_MPNN
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# BLOSUM62 matrix (notebook MPNN_Variability_Blosum_Score_v2)
BLOSUM62 = np.array(
    [
        [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
        [-1, 4, 0, -1, 0, 5, 2, -2, 0, -2, -1, 0, -2, -1, -1, 0, -1, -3, -2, 4],
        [-2, 0, 9, 0, -2, 0, -1, -1, -3, 0, -2, -2, -1, 0, -3, -1, -2, -3, -2, -1],
        [-2, -1, 0, 7, -1, -3, -3, -1, -3, -1, -2, -1, -2, -1, -2, -2, -1, -3, -2, -1],
        [0, 0, -2, -1, 5, 0, -2, -2, -1, 0, -1, -1, -1, 0, -1, 0, -1, -2, -2, 0],
        [-1, 5, 0, -3, 0, 6, 1, -3, 0, -2, 0, 0, -3, -2, -1, 0, -1, -4, -2, 4],
        [-1, 2, -1, -3, -2, 1, 5, -1, -3, 0, -2, 0, -3, -2, -1, 1, 0, -4, -2, 0],
        [0, -2, -1, -1, -2, -3, -1, 6, -2, 0, 0, 1, 0, -3, -1, 0, -2, -2, -2, 1],
        [-2, 0, -3, -3, -1, 0, -3, -2, 8, -1, -3, -2, -1, -2, -2, -2, -2, -3, -2, -1],
        [-1, -2, 0, -1, 0, -2, 0, 0, -1, 5, 2, -2, 0, -2, -1, 0, -1, -3, -1, 3],
        [-1, -1, -2, -2, -1, 0, -2, 0, -3, 2, 4, -1, 0, -2, -1, 1, -1, -4, -2, 0],
        [-1, 0, -2, -1, -1, 0, 0, 1, -2, -2, -1, 5, 0, -2, -2, 0, -1, -3, -1, 0],
        [-1, -2, -1, -2, -1, -3, -3, 0, -1, 0, 0, 0, 6, 0, -3, -1, 0, -2, -2, -1],
        [-2, -1, 0, -1, 0, -2, -2, -3, -2, -2, -2, -2, 0, 7, -1, -3, -2, -1, -3, -2],
        [-1, -1, -3, -2, -1, -1, -1, -1, -2, -1, -1, -2, -3, -1, 8, -1, -3, -2, 1, -2],
        [1, 0, -1, -2, 0, 0, 1, 0, -2, 0, 1, 0, -1, -3, -1, 4, 1, -3, -2, 0],
        [0, -1, -2, -1, -1, -1, 0, -2, -2, -1, -1, -1, 0, -2, -3, 1, 5, -2, -1, 0],
        [-3, -3, -3, -3, -2, -4, -4, -2, -3, -3, -4, -3, -2, -1, -2, -3, -2, 11, 2, -3],
        [-2, -2, -2, -2, -2, -2, -2, -2, -2, -1, -2, -1, -2, -3, 1, -2, -1, 2, 5, -3],
        [0, 4, -1, -1, 0, 4, 0, 1, -1, 3, 0, 0, -1, -2, -2, 0, 0, -3, -3, 4],
    ]
)
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ORDER)}


def blosum_diagonal_avg(seq: str) -> float:
    seq = str(seq).strip()
    if not seq:
        return np.nan
    aas = [c for c in seq if c in AA_TO_IDX]
    if not aas or len(aas) != len(seq):
        return np.nan
    score = sum(BLOSUM62[AA_TO_IDX[aa], AA_TO_IDX[aa]] for aa in aas)
    return score / len(aas)


def load_prepared_df(csv_path: Path, label_T: float) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(csv_path)
    drop_pos = [c for c in df.columns if str(c).isdigit()]
    if drop_pos:
        df = df.drop(columns=drop_pos)
    if "MPNN_sequence" not in df.columns:
        raise ValueError(f"Missing MPNN_sequence in {csv_path}")
    df = df.copy()
    df["MPNN_sequence"] = df["MPNN_sequence"].astype(str).str.strip()
    df["_temperature"] = float(label_T)
    lens = df["MPNN_sequence"].str.len()
    max_len = int(lens.max())
    if max_len == 0:
        raise ValueError(f"Empty sequences in {csv_path}")
    for j in range(max_len):
        df[str(j + 1)] = df["MPNN_sequence"].str[j]
    pos_cols = [str(i) for i in range(1, max_len + 1)]
    df["blosum62_avg"] = df["MPNN_sequence"].map(blosum_diagonal_avg)
    return df, pos_cols


def frequency_matrix(df: pd.DataFrame, pos_cols: list[str]) -> pd.DataFrame:
    n_pos = len(pos_cols)
    return pd.DataFrame(
        {
            f"pos_{i + 1}": {
                aa: (df[pos_cols[i]].dropna().astype(str) == aa).mean() for aa in AA_ORDER
            }
            for i in range(n_pos)
        }
    ).fillna(0)


def shannon_entropy_per_position(freq_mat: pd.DataFrame) -> np.ndarray:
    """freq_mat: rows = AA, cols = pos_*"""
    H = []
    for col in freq_mat.columns:
        p = freq_mat[col].values.astype(float)
        p = p[p > 0]
        H.append(-np.sum(p * np.log(p)))
    return np.array(H)


def _hamming_dist_vs_wt(seq: str, wt: str) -> int:
    s = str(seq).strip()
    w = str(wt).strip()
    L = min(len(s), len(wt))
    if L == 0:
        return abs(len(s) - len(w))
    mism = sum(1 for i in range(L) if s[i] != w[i])
    return mism + abs(len(s) - len(wt))


SS_BOND_PAIR_AND_DIST = [(f"ss_bond_{i}_pair", f"ss_bond_{i}_distance_A") for i in range(1, 5)]

# Native chain-B disulfide pairs (1-based residue indices). AF3 merge tables may also
# report incidental SG–SG contacts under different pair labels; those are excluded from plots.
NATIVE_DISULFIDE_PAIRS_ORDERED: tuple[str, ...] = ("13-26", "20-40", "25-54", "42-52")
NATIVE_DISULFIDE_PAIRS = frozenset(NATIVE_DISULFIDE_PAIRS_ORDERED)


def _wrap_figure_title(text: str, width: int = 48) -> str:
    """Multi-line title for matplotlib (readable line length)."""
    return textwrap.fill(text, width=width, break_long_words=False, break_on_hyphens=True)


# Residue numbers (1-based, chain B) for SG–SG distance in native 6A95 — same labels as AF3 manifests.
NATIVE_PAIR_RESIDUE_PAIRS: tuple[tuple[int, int], ...] = ((13, 26), (20, 40), (25, 54), (42, 52))


def default_native_6a95_pdb_path(repo_root: Path) -> Path:
    """Sibling folder ``003_HPC_RFDiffusion_Results/6A95.pdb`` under ``002_output``."""
    return (repo_root.parent / "003_HPC_RFDiffusion_Results" / "6A95.pdb").resolve()


def chain_b_sg_sg_distance_A(pdb_path: Path, chain_id: str, res_a: int, res_b: int) -> float:
    """Euclidean SG–SG distance (Å) for two standard residues."""
    try:
        from Bio.PDB import PDBParser
    except ImportError as e:
        raise RuntimeError("Native PDB distances require biopython: pip install biopython") from e

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    chain = structure[0][chain_id]
    rid_a = (" ", res_a, " ")
    rid_b = (" ", res_b, " ")
    ra = chain[rid_a]
    rb = chain[rid_b]
    for r, n, lab in ((ra, res_a, "first"), (rb, res_b, "second")):
        rn = r.get_resname()
        if rn not in ("CYS", "CYX", "CYM"):
            raise ValueError(f"Chain {chain_id} res {n} is {rn!r}, expected cysteine ({lab} of pair)")
    ca = np.asarray(ra["SG"].get_coord(), dtype=float)
    cb = np.asarray(rb["SG"].get_coord(), dtype=float)
    return float(np.linalg.norm(ca - cb))


def native_chain_b_sg_distances_from_pdb(
    pdb_path: Path, chain_id: str = "B"
) -> dict[str, float]:
    """Map ``'13-26'`` -> distance (Å) for each native pair."""
    out: dict[str, float] = {}
    for a, b in NATIVE_PAIR_RESIDUE_PAIRS:
        lo, hi = sorted((a, b))
        pk = f"{lo}-{hi}"
        out[pk] = chain_b_sg_sg_distance_A(pdb_path, chain_id, lo, hi)
    return out


def save_cys_sg_violin_figures(
    out: Path,
    cys_long: pd.DataFrame,
    temp_order_three: list[float],
    *,
    native_sg_by_pair: dict[str, float] | None,
    native_pdb_label: str,
    filename_suffix: str,
) -> None:
    """
    ``filename_suffix`` ``""`` → base filenames; ``"_with_native6a95"`` → separate variant
    with native horizontal reference (facets) and text box (pooled).
    """
    sns.set_theme(style="whitegrid", context="talk")
    extra_title = (
        "\n(+ native 6A95 PDB, chain B SG–SG)"
        if native_sg_by_pair and filename_suffix
        else ""
    )

    fig_cys, ax_cys = plt.subplots(figsize=(8, 5))
    sns.violinplot(
        data=cys_long,
        x="_temperature",
        y="sg_sg_distance_A",
        ax=ax_cys,
        inner="box",
        cut=0,
        order=temp_order_three,
    )
    ax_cys.axhline(2.05, color="gray", ls="--", lw=1, alpha=0.75, label="Typical S–S (~2.05 Å)")
    if native_sg_by_pair:
        handles, labels = ax_cys.get_legend_handles_labels()
        ax_cys.legend(handles[:1], labels[:1], loc="upper right", frameon=True)
        box_lines = [f"PDB {native_pdb_label}, chain B — SG–SG (Å)", ""]
        for pk in NATIVE_DISULFIDE_PAIRS_ORDERED:
            if pk in native_sg_by_pair:
                box_lines.append(f"  {pk}:  {native_sg_by_pair[pk]:.3f}")
        ax_cys.text(
            0.02,
            0.98,
            "\n".join(box_lines),
            transform=ax_cys.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.7", alpha=0.92),
            family="monospace",
        )
    else:
        ax_cys.legend(loc="upper right", frameon=True)

    ax_cys.set_xlabel("MPNN sampling temperature")
    ax_cys.set_ylabel("Cys SG–SG distance (Å)")
    ax_cys.set_title(
        _wrap_figure_title(
            "AF3 merge: native disulfide SG–SG distances "
            "(13–26, 20–40, 25–54, 42–52 pooled)"
            + extra_title
        )
    )
    fig_cys.tight_layout()
    fig_cys.savefig(
        out / f"violin_cys_sg_distance_by_temperature{filename_suffix}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig_cys)

    pair_order = [p for p in NATIVE_DISULFIDE_PAIRS_ORDERED if (cys_long["cys_pair"] == p).any()]
    g = sns.catplot(
        data=cys_long,
        x="_temperature",
        y="sg_sg_distance_A",
        col="cys_pair",
        col_order=pair_order,
        col_wrap=2,
        kind="violin",
        inner="box",
        cut=0,
        order=temp_order_three,
        height=4.0,
        aspect=1.1,
        sharey=True,
    )
    g.set_axis_labels("MPNN sampling temperature", "SG–SG distance (Å)")
    g.fig.suptitle(
        _wrap_figure_title(
            "AF3 merge: native disulfide SG–SG distance by pair and MPNN temperature "
            "(chain B: 13–26, 20–40, 25–54, 42–52)"
            + extra_title
        ),
        y=1.02,
    )
    g.fig.subplots_adjust(top=0.82)
    for ax, pk in zip(g.axes.flatten(), pair_order):
        ax.axhline(2.05, color="gray", ls="--", lw=0.85, alpha=0.65)
        if native_sg_by_pair and pk in native_sg_by_pair:
            ax.axhline(
                native_sg_by_pair[pk],
                color="black",
                ls="--",
                lw=1.35,
                alpha=0.95,
                label="6A95 native",
            )
            ax.legend(loc="upper right", fontsize=8, frameon=True)
    g.savefig(
        out / f"violin_cys_sg_distance_by_pair_and_temperature{filename_suffix}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(g.fig)


def _normalize_cys_pair_label(pair_val) -> str | None:
    """Normalize '25-54' / '54-25' -> '25-54'."""
    if pair_val is None or (isinstance(pair_val, float) and np.isnan(pair_val)):
        return None
    s = str(pair_val).strip()
    if "-" not in s:
        return None
    parts = s.split("-", 1)
    if len(parts) != 2:
        return None
    try:
        a, b = int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        return None
    lo, hi = sorted((a, b))
    return f"{lo}-{hi}"


def af3_manifest_sg_distances_long(df: pd.DataFrame, label_T: float) -> pd.DataFrame:
    """One row per SG–SG distance from AF3 merge manifest columns."""
    rows: list[dict] = []
    cols_ok = all(
        pc in df.columns and dc in df.columns for pc, dc in SS_BOND_PAIR_AND_DIST
    )
    if not cols_ok:
        return pd.DataFrame(columns=["_temperature", "cys_pair", "sg_sg_distance_A"])

    for _, r in df.iterrows():
        for pcol, dcol in SS_BOND_PAIR_AND_DIST:
            pk = _normalize_cys_pair_label(r.get(pcol))
            dv = pd.to_numeric(r.get(dcol), errors="coerce")
            if pk is None or pd.isna(dv):
                continue
            rows.append(
                {
                    "_temperature": float(label_T),
                    "cys_pair": pk,
                    "sg_sg_distance_A": float(dv),
                }
            )
    return pd.DataFrame(rows)


def _reference_row_index(df: pd.DataFrame) -> int:
    """Prefer explicit native basename; else row 0 (notebook-style reference)."""
    if "basename" in df.columns:
        for i in range(len(df)):
            bs = str(df.iloc[i].get("basename", "") or "").lower()
            if "native" in bs or "6a95_chain_b_native" in bs.replace(" ", "_"):
                return i
    return 0


def plot_v1_v2_variability_heatmaps(
    df: pd.DataFrame,
    pos_cols: list[str],
    out_png: Path,
    title_suffix: str,
    *,
    heatmap_max_rows: int = 800,
) -> None:
    """
    Notebook ``MPNN_Variability_Blosum_Score_v2`` cell 5: V1 = 20 aa (tab20),
    V2 = grouped chemistry. Reference / WT row pinned at the top; remaining rows
    sorted by Hamming distance to that sequence (most different just below ref).
    """
    n = len(df)
    if n == 0:
        return
    ref_i = _reference_row_index(df)
    wt_seq = str(df.iloc[ref_i]["MPNN_sequence"]).strip()
    others = [i for i in range(n) if i != ref_i]
    others.sort(key=lambda i: _hamming_dist_vs_wt(str(df.iloc[i]["MPNN_sequence"]), wt_seq), reverse=True)
    order_idx = [ref_i] + others
    plot_df = df.iloc[order_idx].reset_index(drop=True)
    hm = max(0, int(heatmap_max_rows))
    if hm > 0 and len(plot_df) > hm:
        plot_df = plot_df.iloc[:hm]

    heatmap_data = plot_df[pos_cols].copy()
    aa_order = list("ACDEFGHIKLMNPQRSTVWY")
    aa_to_int = {aa: i for i, aa in enumerate(aa_order)}
    int_data = heatmap_data.map(lambda x: aa_to_int.get(x, np.nan))

    palette_v1 = sns.color_palette("tab20", 20)
    cmap_v1 = ListedColormap(palette_v1)

    custom_v2_colors = [
        "#E64B35",
        "#4DBBD5",
        "#EBC033",
        "#00A087",
        "#BC3C29",
        "#8491B4",
        "#7E6148",
        "#B09C85",
        "#3C5488",
        "#F39B7F",
        "#4DBBD5",
        "#91D1C2",
        "#8491B4",
        "#CCCCCC",
        "#999999",
    ]
    palette_v2 = sns.color_palette(custom_v2_colors[:15])

    def get_v2_color_index(aa):
        if aa in ("D", "E"):
            return 0
        if aa in ("K", "R"):
            return 1
        if aa in ("V", "L", "I"):
            return 2
        if aa in ("W", "Y", "F"):
            return 3
        remaining = "ACGHMNPQST"
        if aa in remaining:
            return 4 + remaining.find(aa)
        return 14

    int_data_v2 = heatmap_data.map(get_v2_color_index)
    cmap_v2 = ListedColormap(palette_v2)

    _show_yticks = len(heatmap_data) <= 40
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(22, 18))

    sns.heatmap(int_data, ax=ax1, cmap=cmap_v1, cbar=False, yticklabels=_show_yticks, vmin=0, vmax=19)
    ax1.set_ylabel("sequence index (WT / ref at top)")
    ax1.set_title(f"V1: 20 residues in 20 colors — {title_suffix}", fontsize=16)
    legend_elements_v1 = [Patch(facecolor=palette_v1[i], label=aa_order[i]) for i in range(20)]
    ax1.legend(handles=legend_elements_v1, title="Amino acids", loc="center left", bbox_to_anchor=(1, 0.5), ncol=2)

    sns.heatmap(int_data_v2, ax=ax2, cmap=cmap_v2, cbar=False, yticklabels=_show_yticks, vmin=0, vmax=14)
    ax2.set_ylabel("sequence index (WT / ref at top)")
    ax2.set_title(f"V2: grouped residues — {title_suffix}", fontsize=16)
    v2_labels = ["Acidic (D,E)", "Basic (K,R)", "Aliphatic (V,L,I)", "Aromatic (W,Y,F)"] + list("ACGHMNPQST")
    legend_elements_v2 = [
        Patch(facecolor=palette_v2[i], label=v2_labels[i]) for i in range(min(len(v2_labels), len(palette_v2)))
    ]
    ax2.legend(handles=legend_elements_v2, title="Residue groups", loc="center left", bbox_to_anchor=(1, 0.5))

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="004_MPNN repository root",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: repo output/figures/mpnn_variability_three_T)",
    )
    ap.add_argument(
        "--native-pdb",
        type=Path,
        default=None,
        help="6A95 (or compatible) PDB for chain-B Cys SG–SG reference lines "
        "(default: ../003_HPC_RFDiffusion_Results/6A95.pdb next to repo root)",
    )
    ap.add_argument(
        "--no-native-pdb",
        action="store_true",
        help="Do not build *_with_native6a95.png figures or native_6a95_chainB_sg_distances.csv",
    )
    args = ap.parse_args()
    repo = args.repo_root.resolve()
    out = args.out_dir or (repo / "output" / "figures" / "mpnn_variability_three_T")
    out.mkdir(parents=True, exist_ok=True)

    inputs_dir = repo / "data" / "inputs"
    specs = [
        (0.4, inputs_dir / "colabfold_top200_ranked_cys_native_match.csv"),
        (0.5, inputs_dir / "colabfold_top200_ranked_cys_native_match_soluble_260820_T05.csv"),
        (0.8, inputs_dir / "colabfold_top200_ranked_cys_native_match_soluble_260823_T08.csv"),
    ]
    # Parallel AF3 merge manifests (SG–SG distances); filenames match build_colabfold_af3_manifest.py outputs.
    af3_manifest_specs = [
        (0.4, inputs_dir / "colabfold_top200_ranked_cys_native_match_af3_15apr2026_manifest.csv"),
        (0.5, inputs_dir / "colabfold_top200_ranked_cys_native_match_soluble_260820_T05_af3_16apr2026_manifest.csv"),
        (0.8, inputs_dir / "colabfold_top200_ranked_cys_native_match_soluble_260823_T08_af3_16apr2026_manifest.csv"),
    ]
    temp_order_three = [0.4, 0.5, 0.8]

    all_rows: list[pd.DataFrame] = []
    freq_by_T: dict[float, pd.DataFrame] = {}
    ent_by_T: dict[float, np.ndarray] = {}

    for T, path in specs:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}")
        df, pos_cols = load_prepared_df(path, T)
        fm = frequency_matrix(df, pos_cols)
        freq_by_T[T] = fm
        ent_by_T[T] = shannon_entropy_per_position(fm)
        meta_cols = [
            c
            for c in (
                "colabfold_rank",
                "Sr No",
                "sr_no_chunk",
                "basename",
                "T",
                "global_score",
                "score",
                "seq_recovery",
            )
            if c in df.columns
        ]
        slim = df[meta_cols + ["MPNN_sequence", "blosum62_avg", "_temperature"]].copy()
        slim["source_csv"] = path.name
        all_rows.append(slim)
        fm.to_csv(out / f"aa_frequency_per_position_T{T}.csv")
        slim.to_csv(out / f"blosum62_per_sequence_T{T}.csv", index=False)

        ref_i = _reference_row_index(df)
        plot_v1_v2_variability_heatmaps(
            df,
            pos_cols,
            out / f"mpnn_variability_v1_v2_heatmap_T{T}.png",
            title_suffix=f"T={T}, n={len(df)}, reference row index={ref_i} (native basename if present, else rank-1 design)",
        )

    long_df = pd.concat(all_rows, ignore_index=True)

    long_df.to_csv(out / "blosum62_per_sequence_all_temperatures.csv", index=False)

    # --- Figures ---
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.violinplot(data=long_df, x="_temperature", y="blosum62_avg", ax=ax, inner="box", cut=0)
    ax.set_xlabel("MPNN sampling temperature")
    ax.set_ylabel("BLOSUM62 diagonal average (per sequence)")
    ax.set_title("ColabFold top-200 soluble cohort: BLOSUM62 self-score by T")
    fig.tight_layout()
    fig.savefig(out / "violin_blosum62_by_temperature.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(9, 5))
    for T in sorted(freq_by_T.keys()):
        H = ent_by_T[T]
        ax2.plot(np.arange(1, len(H) + 1), H, label=f"T={T}", lw=2, alpha=0.9)
    ax2.set_xlabel("Position (1-based)")
    ax2.set_ylabel("Shannon entropy (nat)")
    ax2.set_title("Per-position sequence variability (from AA frequencies)")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(out / "entropy_per_position_by_temperature.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig2)

    # AA frequency heatmaps (notebook cell 6 style), one panel per T
    n_pos = next(iter(freq_by_T.values())).shape[1]
    fig_hm, axes_hm = plt.subplots(3, 1, figsize=(max(12, n_pos * 0.22), 14), sharex=True)
    for ax_hm, T in zip(axes_hm, sorted(freq_by_T.keys())):
        sns.heatmap(freq_by_T[T], cmap="YlGnBu", cbar_kws={"label": "Frequency"}, ax=ax_hm)
        ax_hm.set_ylabel("Amino acid")
        ax_hm.set_title(f"MPNN amino-acid frequency by position (T={T})")
    axes_hm[-1].set_xlabel(f"Position (1–{n_pos})")
    for ax_hm in axes_hm:
        ax_hm.tick_params(axis="x", rotation=90)
    fig_hm.tight_layout()
    fig_hm.savefig(out / "aa_freq_heatmap_by_temperature.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig_hm)

    # BLOSUM vs colabfold_rank (trace within each run)
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    for T, _path in specs:
        sub = long_df[long_df["_temperature"] == T].dropna(subset=["colabfold_rank", "blosum62_avg"])
        if sub.empty:
            continue
        sub = sub.sort_values("colabfold_rank")
        ax3.plot(
            sub["colabfold_rank"],
            sub["blosum62_avg"],
            marker=".",
            ls="",
            alpha=0.35,
            label=f"T={T}",
        )
    ax3.set_xlabel("colabfold_rank (1 = best global_score in that T run)")
    ax3.set_ylabel("blosum62_avg")
    ax3.set_title("BLOSUM62 diagonal average vs ColabFold rank (each temperature)")
    ax3.legend(markerscale=3)
    fig3.tight_layout()
    fig3.savefig(out / "scatter_blosum_vs_colabfold_rank_by_T.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig3)

    # --- Cys SG–SG distances from AF3 merge manifests (when present) ---
    cys_long_parts: list[pd.DataFrame] = []
    for T, mpath in af3_manifest_specs:
        if not mpath.is_file():
            print(f"Note: AF3 manifest missing (Cys distance plot skips T={T}): {mpath}", flush=True)
            continue
        mdf = pd.read_csv(mpath)
        part = af3_manifest_sg_distances_long(mdf, T)
        if part.empty:
            print(f"Note: no ss_bond distance columns or all empty in {mpath.name}", flush=True)
        else:
            cys_long_parts.append(part)
    cys_long = pd.concat(cys_long_parts, ignore_index=True) if cys_long_parts else pd.DataFrame()

    if not cys_long.empty:
        n_before = len(cys_long)
        bad = cys_long[~cys_long["cys_pair"].isin(NATIVE_DISULFIDE_PAIRS)]
        if not bad.empty:
            print(
                "Note: excluding non-native ss_bond pair labels (not in "
                f"{sorted(NATIVE_DISULFIDE_PAIRS)}): {bad['cys_pair'].value_counts().to_dict()}",
                flush=True,
            )
        cys_long = cys_long[cys_long["cys_pair"].isin(NATIVE_DISULFIDE_PAIRS)].copy()
        n_after = len(cys_long)
        if n_after < n_before:
            print(f"Note: kept {n_after}/{n_before} SG–SG rows after native-pair filter.", flush=True)

    native_sg: dict[str, float] | None = None
    native_pdb_resolved: Path | None = None
    if not args.no_native_pdb:
        cand = args.native_pdb.resolve() if args.native_pdb else default_native_6a95_pdb_path(repo)
        if cand.is_file():
            try:
                native_sg = native_chain_b_sg_distances_from_pdb(cand)
                native_pdb_resolved = cand
                pd.DataFrame(
                    [
                        {
                            "cys_pair": pk,
                            "sg_sg_distance_A": round(native_sg[pk], 4),
                            "pdb_path": str(cand.resolve()),
                            "chain_id": "B",
                        }
                        for pk in NATIVE_DISULFIDE_PAIRS_ORDERED
                    ]
                ).to_csv(out / "native_6a95_chainB_sg_distances.csv", index=False)
                print(f"Wrote native chain-B SG–SG distances from {cand.name}", flush=True)
            except Exception as e:
                print(f"Warning: could not compute native SG–SG distances from {cand}: {e}", flush=True)
                native_sg = None
        else:
            print(f"Note: native PDB not found ({cand}); skip *_with_native6a95 figures.", flush=True)

    if not cys_long.empty:
        cys_long.to_csv(out / "cys_sg_sg_distances_long.csv", index=False)
        save_cys_sg_violin_figures(
            out,
            cys_long,
            temp_order_three,
            native_sg_by_pair=None,
            native_pdb_label="",
            filename_suffix="",
        )
        if native_sg and native_pdb_resolved is not None:
            save_cys_sg_violin_figures(
                out,
                cys_long,
                temp_order_three,
                native_sg_by_pair=native_sg,
                native_pdb_label=native_pdb_resolved.name,
                filename_suffix="_with_native6a95",
            )

    summary_lines = [
        "MPNN variability + BLOSUM (notebook v2 logic), three temperatures.",
        "T=0.4 uses colabfold_top200_ranked_cys_native_match.csv (historical top-200 at T=0.4).",
        "T=0.5 / T=0.8 use soluble job top-200 CSVs.",
        "Sequences do not overlap across temperatures (independent MPNN samples).",
        "",
        long_df.groupby("_temperature")["blosum62_avg"].agg(["count", "mean", "std"]).to_string(),
        "",
    ]
    if not cys_long.empty:
        summary_lines.extend(
            [
                "",
                "Cys SG–SG distances (AF3 manifests; rows filtered to native pairs 13-26, 20-40, 25-54, 42-52):",
                cys_long.groupby("_temperature")["sg_sg_distance_A"].agg(["count", "mean", "std"]).to_string(),
                f"Long table: {out / 'cys_sg_sg_distances_long.csv'}",
            ]
        )
        if native_sg and native_pdb_resolved is not None:
            summary_lines.extend(
                [
                    "",
                    f"Native 6A95 reference SG–SG (PDB {native_pdb_resolved.name}): see {out / 'native_6a95_chainB_sg_distances.csv'}",
                    "Figures with overlay: violin_cys_sg_distance_by_temperature_with_native6a95.png, "
                    "violin_cys_sg_distance_by_pair_and_temperature_with_native6a95.png",
                ]
            )
    else:
        summary_lines.append("")
        summary_lines.append(
            "Cys SG–SG distance plots skipped (no AF3 manifest data or ss_bond columns empty)."
        )
    if native_sg and native_pdb_resolved is not None and cys_long.empty:
        summary_lines.extend(
            [
                "",
                f"Native 6A95 SG–SG table only: {out / 'native_6a95_chainB_sg_distances.csv'}",
            ]
        )
    summary_lines.extend(["", f"Output directory: {out}"])
    (out / "run_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n".join(summary_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
