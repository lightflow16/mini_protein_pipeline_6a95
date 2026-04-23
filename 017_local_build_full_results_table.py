"""
Build comprehensive results table for ALL MPNN sequences across all three temperatures.
All sequences from the combined 3-T manifest; PyRosetta data filled in where computed.

WHAT IT DOES:
  Joins: combined manifest, AF3-merged PyRosetta binding energies,
  ColabFold-multimer PyRosetta binding energies, AF3 metrics JSONs,
  selection summary, and PyMOL rendered images.
  Outputs: an HTML results table (colour-coded) and a CSV.

  Run 016_local_render_pymol_images.py before this script to embed PNG thumbnails.

USAGE:
  # Minimal — auto-detects project root:
  python 017_local_build_full_results_table.py

  # Explicit paths:
  python 017_local_build_full_results_table.py \\
    --pipeline-root /path/to/project \\
    --manifest data/inputs/colabfold_top200_soluble_three_t_af3_manifest.csv \\
    --af3-binding-csv output/pyrosetta/af3_merged/binding_energies_merged.csv \\
    --cf-binding-csv  output/pyrosetta/colabfold_multimer/binding_energies_merged.csv \\
    --selection-csv   output/reports/selection_summary_top25.csv \\
    --pymol-manifest  output/figures/pymol_views/pymol_images_manifest.json \\
    --out-html output/reports/all_mpnn_results_table.html \\
    --out-csv  output/reports/all_mpnn_results_table.csv

Changes vs v1 (build_results_table.py):
  - All manifest rows (not just PyRosetta-evaluated subset)
  - Added: MPNN score, seq recovery, PyMOL structure images (complex + binder)
  - 6A95 native reference row with PyRosetta values + PISA note
  - High-dG CF values flagged with tooltip explaining clashed structures
  - Paths via argparse (no hardcoded local paths)
"""

import argparse
import base64
import csv
import glob
import json
import os
import sys
from pathlib import Path


def _find_pipeline_root(start: Path) -> Path:
    candidate = start
    for _ in range(6):
        if (candidate / "data" / "inputs").is_dir() and (candidate / "output").is_dir():
            return candidate
        candidate = candidate.parent
    return start


def _glob_first(pattern: str) -> str | None:
    matches = sorted(glob.glob(pattern, recursive=True))
    return matches[0] if matches else None


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline-root", type=Path, default=None,
                    help="Project root (contains data/inputs/ and output/). Auto-detected if omitted.")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="Combined 3-T manifest CSV (from 007_local_build_three_t_manifests.py).")
    ap.add_argument("--af3-binding-csv", type=Path, default=None,
                    help="PyRosetta binding energies for AF3-merged structures (from step 011/013).")
    ap.add_argument("--cf-binding-csv", type=Path, default=None,
                    help="PyRosetta binding energies for ColabFold multimer structures (optional).")
    ap.add_argument("--selection-csv", type=Path, default=None,
                    help="Selection summary CSV (from 014_local_build_selection_summary.py).")
    ap.add_argument("--pymol-manifest", type=Path, default=None,
                    help="PyMOL images manifest JSON (from 016_local_render_pymol_images.py).")
    ap.add_argument("--af3-json-glob", type=str, default=None,
                    help="Glob for *_metrics.json under AF3 output tree. Default: output/alphafold_server/**/*_metrics.json")
    ap.add_argument("--out-html", type=Path, default=None,
                    help="Output HTML table path. Default: output/reports/all_mpnn_results_table.html")
    ap.add_argument("--out-csv", type=Path, default=None,
                    help="Output CSV path. Default: output/reports/all_mpnn_results_table.csv")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    root = args.pipeline_root or _find_pipeline_root(Path(__file__).resolve().parent)
    print(f"Pipeline root: {root}")

    # ── Resolve input paths ────────────────────────────────────────────────────
    manifest_path = args.manifest or Path(
        _glob_first(str(root / "data/inputs/colabfold_top200_soluble_three_t_*manifest*disulf*.csv")) or
        _glob_first(str(root / "data/inputs/colabfold_top200_soluble_three_t_*manifest*.csv")) or ""
    )
    af3_csv_path = args.af3_binding_csv or Path(
        _glob_first(str(root / "output/pyrosetta/**/binding_energies_merged.csv")) or ""
    )
    cf_csv_path = args.cf_binding_csv  # optional — may not exist
    sel_csv_path = args.selection_csv or Path(
        _glob_first(str(root / "output/reports/selection_summary_top25*.csv")) or
        _glob_first(str(root / "output/reports/selection_summary_top20*.csv")) or ""
    )
    pymol_manifest = args.pymol_manifest or (root / "output/figures/pymol_views/pymol_images_manifest.json")
    af3_json_glob  = args.af3_json_glob  or str(root / "output/alphafold_server/**/*_metrics.json")
    out_html = args.out_html or (root / "output/reports/all_mpnn_results_table.html")
    out_csv  = args.out_csv  or (root / "output/reports/all_mpnn_results_table.csv")

    for label, p in [("manifest", manifest_path), ("selection CSV", sel_csv_path)]:
        if not p or not Path(p).is_file():
            print(f"ERROR: {label} not found: {p}", file=sys.stderr)
            print("  Run earlier pipeline steps first (007, 014).", file=sys.stderr)
            return 1

    # ── Load PyMOL image manifest ──────────────────────────────────────────────
    pymol_imgs: dict = {}
    if Path(pymol_manifest).exists():
        with open(pymol_manifest) as f:
            pymol_imgs = json.load(f)
        print(f"PyMOL images: {len(pymol_imgs)} designs loaded.")

    # ── Helpers ────────────────────────────────────────────────────────────────
    def fmt(v, d=2):
        try:    return f"{float(v):.{d}f}"
        except: return "—"

    def fmti(v):
        try:    return str(int(float(v)))
        except: return "—"

    def pct(v):
        try:    return f"{float(v)*100:.0f}%"
        except: return "—"

    # ── Load PyRosetta AF3-merged binding energies (keyed on PDB stem) ─────────
    af3_ros: dict = {}
    if af3_csv_path and Path(af3_csv_path).is_file():
        with open(af3_csv_path) as f:
            for row in csv.DictReader(f):
                af3_ros[row["design"].strip()] = row
        print(f"AF3 PyRosetta: {len(af3_ros)} rows from {af3_csv_path}")
    else:
        print(f"WARN: AF3 binding energy CSV not found ({af3_csv_path}). AF3 ΔG column will be empty.")

    # ── Load PyRosetta ColabFold-multimer energies (keyed on sequence) ─────────
    cf_ros_by_seq: dict = {}
    if cf_csv_path and Path(cf_csv_path).is_file():
        with open(cf_csv_path) as f:
            for row in csv.DictReader(f):
                seq = row.get("observed_chain_sequence", "").strip()
                if seq:
                    cf_ros_by_seq[seq] = row
        print(f"CF PyRosetta:  {len(cf_ros_by_seq)} rows from {cf_csv_path}")
    else:
        print("WARN: ColabFold multimer binding energy CSV not provided. CF ΔG column will be empty.")

    # ── Load AF3 metrics JSONs ─────────────────────────────────────────────────
    json_by_stem: dict = {}
    for jpath in glob.glob(af3_json_glob, recursive=True):
        stem = Path(jpath).stem.replace("_metrics", "") + "_AB"
        try:
            with open(jpath) as f:
                d = json.load(f)
            conf = d.get("alphafold_server_summary_confidences", {})
            json_by_stem[stem] = {
                "ptm":       conf.get("ptm", ""),
                "pae_mean":  d.get("alphafold_server_pae_mean", ""),
                "json_plddt":d.get("alphafold_server_atom_plddt_mean", ""),
                "rmsd_json": d.get("toxin_ca_rmsd_vs_native_chain_B_after_align", ""),
                "dockq_json":d.get("pseudo_dockq_score", ""),
                "irmsd_json":d.get("pseudo_dockq_irms_interface_ca_A", ""),
            }
        except Exception:
            pass
    print(f"AF3 metrics JSONs: {len(json_by_stem)} loaded")

    # ── Load selection summary ─────────────────────────────────────────────────
    sel_rank_by_seq:  dict = {}
    merged_pdb_by_seq: dict = {}
    with open(sel_csv_path) as f:
        for row in csv.DictReader(f):
            seq = row.get("MPNN_sequence", "").strip()
            if seq:
                sel_rank_by_seq[seq] = row.get("selection_rank", "")
                mp = row.get("merged_pdb_path", "").strip()
                if mp:
                    merged_pdb_by_seq[seq] = mp

    # ── Native 6A95 reference values ──────────────────────────────────────────
    NATIVE_SEQ = "SAKDGDVEGPAGCKKYDVECDSGECCQKQYLWYKWRPLDCRCLKSGFFSSKCVCRDV"
    nat_af3 = af3_ros.get("00_wildtype_6A95_native_colabfold", {})
    nat_cf  = cf_ros_by_seq.get(NATIVE_SEQ, {})

    # ── Build records ──────────────────────────────────────────────────────────
    records = []
    with open(manifest_path) as f:
        for row in csv.DictReader(f):
            seq        = row.get("MPNN_sequence", "").strip()
            af3_folder = row.get("af3_fold_folder", "").strip()
            basename   = row.get("basename", "").strip()
            sr_no      = row.get("Sr No", "").strip()
            T_val      = row.get("T", "").strip()
            cf_rank    = row.get("colabfold_rank", "").strip()
            mpnn_score = row.get("score", "").strip()
            mpnn_gscore= row.get("global_score", "").strip()
            seq_rec    = row.get("seq_recovery", "").strip()

            best_model = row.get("max_plddt_model", "").strip()
            model_plddts = {f"Model {i}": row.get(f"model_{i}_plDDT","") for i in range(5)}
            best_plddt = model_plddts.get(best_model, "")

            worst_loop = row.get("worst_loop_plddt", "").strip()
            rmsd       = row.get("merge_rmsd_to_native_chain_B", "").strip()
            irmsd      = row.get("merge_interface_rmsd_ca_A", "").strip()
            dockq      = row.get("merge_dockq_score", "").strip()
            gate       = row.get("merge_gate_passed", "").strip()
            gate_path  = row.get("merge_gate_path", "").strip()
            fold_status= row.get("fold_merge_status", "").strip()

            ss_bonds = []
            for i in range(1, 5):
                pair = row.get(f"ss_bond_{i}_pair", "")
                dist = row.get(f"ss_bond_{i}_distance_A", "")
                if pair:
                    ss_bonds.append(f"{pair}({fmt(dist,2)}Å)")
            ss_str = " ".join(ss_bonds) if ss_bonds else "—"

            af3_row = {}
            jm: dict = {}
            if af3_folder and af3_folder not in ("", "skipped_no_fold"):
                for stem_key, a_row in af3_ros.items():
                    if a_row.get("observed_chain_sequence","").strip() == seq:
                        af3_row = a_row
                        jm = json_by_stem.get(stem_key, {})
                        break
            if not jm and seq:
                for stem_key, a_row in af3_ros.items():
                    if a_row.get("observed_chain_sequence","").strip() == seq:
                        jm = json_by_stem.get(stem_key, {})
                        break

            if not best_plddt: best_plddt = fmt(jm.get("json_plddt",""))
            if not rmsd:  rmsd  = fmt(jm.get("rmsd_json",""))
            if not irmsd: irmsd = fmt(jm.get("irmsd_json",""))
            if not dockq: dockq = fmt(jm.get("dockq_json",""))

            ptm      = fmt(jm.get("ptm",""))
            pae_mean = fmt(jm.get("pae_mean",""))

            cf_row   = cf_ros_by_seq.get(seq, {})
            sel_rank = sel_rank_by_seq.get(seq, "")

            pymol_key = ""
            mp = merged_pdb_by_seq.get(seq, "")
            if mp:
                pymol_key = Path(mp).stem.replace("_merged_6a95_AB", "")
            elif af3_folder:
                for pk in pymol_imgs:
                    if af3_folder in pk:
                        pymol_key = pk
                        break

            dg_cf_raw = cf_row.get("pyrosetta_binding_dG","")
            dg_cf_str = fmt(dg_cf_raw)
            cf_clashed = False
            try:
                if float(dg_cf_raw) > 1000:
                    cf_clashed = True
            except Exception: pass

            records.append({
                "sel_rank":  sel_rank,
                "sr_no":     sr_no,
                "basename":  basename,
                "seq":       seq,
                "T":         T_val,
                "cf_rank":   cf_rank,
                "mpnn_score":fmt(mpnn_score),
                "mpnn_gscore":fmt(mpnn_gscore),
                "seq_rec":   pct(seq_rec),
                "fold_status":fold_status,
                "gate":      gate,
                "gate_path": gate_path,
                "plddt":     fmt(best_plddt),
                "worst_loop":fmt(worst_loop),
                "pae_mean":  pae_mean,
                "ptm":       ptm,
                "rmsd":      fmt(rmsd),
                "irmsd":     fmt(irmsd),
                "dockq":     fmt(dockq),
                "ss_bonds":  ss_str,
                "dg_cf":     dg_cf_str,
                "cf_clashed":cf_clashed,
                "hb_cf":     fmti(cf_row.get("pyrosetta_interface_hbonds","")),
                "bsa_cf":    fmt(cf_row.get("bsa","")),
                "sc_cf":     fmt(cf_row.get("pyrosetta_interface_sc","")),
                "nc_cf":     cf_row.get("n_contacts","—"),
                "dg_af3":    fmt(af3_row.get("pyrosetta_binding_dG","")),
                "hb_af3":    fmti(af3_row.get("pyrosetta_interface_hbonds","")),
                "bsa_af3":   fmt(af3_row.get("bsa","")),
                "sc_af3":    fmt(af3_row.get("pyrosetta_interface_sc","")),
                "nc_af3":    af3_row.get("n_contacts","—"),
                "pymol_key": pymol_key,
            })

    def sort_key(r):
        has_rank = r["sel_rank"] != ""
        rank = int(r["sel_rank"]) if has_rank else 9999
        try:    dg = float(r["dg_af3"].replace("—","99999"))
        except: dg = 99999
        try:    cf = int(r["cf_rank"])
        except: cf = 9999
        return (1 if has_rank else 2, rank, dg, cf)

    records.sort(key=sort_key)

    # ── Write CSV ──────────────────────────────────────────────────────────────
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()), extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    print(f"CSV → {out_csv}")

    # ── Colour helpers ─────────────────────────────────────────────────────────
    def bg_dg(v, clashed=False):
        if clashed: return "#e8d5f0"
        try:
            x = float(v)
            if x < 0:    return "#c8f7c5"
            if x < 50:   return "#d5f5e3"
            if x < 150:  return "#fff3cd"
            if x < 500:  return "#fde8d8"
            return "#f8d7da"
        except: return "white"

    def bg_rmsd(v):
        try:
            x = float(v)
            if x < 1.3:  return "#c8f7c5"
            if x < 1.6:  return "#d5f5e3"
            if x < 2.0:  return "#fff3cd"
            return "#f8d7da"
        except: return "white"

    def bg_plddt(v):
        try:
            x = float(v)
            if x >= 88:  return "#c8f7c5"
            if x >= 80:  return "#d5f5e3"
            if x >= 70:  return "#fff3cd"
            return "#f8d7da"
        except: return "white"

    def bg_dockq(v):
        try:
            x = float(v)
            if x > 0.80:  return "#c8f7c5"
            if x > 0.73:  return "#d5f5e3"
            if x > 0.65:  return "#fff3cd"
            return "#f8d7da"
        except: return "white"

    def bg_score(v):
        try:
            x = float(v)
            if x < 1.30:  return "#c8f7c5"
            if x < 1.45:  return "#d5f5e3"
            return "#fff3cd"
        except: return "white"

    def rank_badge(r):
        if not r: return '<span style="color:#ccc">—</span>'
        color = "#2980b9" if int(r) <= 10 else "#7f8c8d"
        return f'<span style="background:{color};color:white;padding:1px 6px;border-radius:10px;font-weight:bold;font-size:0.85em">#{r}</span>'

    _img_b64_cache: dict = {}

    def _b64(path):
        if path not in _img_b64_cache:
            with open(path, "rb") as f:
                _img_b64_cache[path] = "data:image/png;base64," + base64.b64encode(f.read()).decode()
        return _img_b64_cache[path]

    def img_cell(pymol_key, kind, label, thumb_w):
        imgs = pymol_imgs.get(pymol_key, {})
        abs_path = imgs.get(f"{kind}_png", "")
        if abs_path and os.path.exists(abs_path):
            src = _b64(abs_path)
            fname = Path(abs_path).name
            rel = f"../figures/pymol_views/{fname}"
            return (f'<td style="text-align:center;padding:2px;min-width:{thumb_w+8}px">'
                    f'<a href="{rel}" target="_blank">'
                    f'<img src="{src}" width="{thumb_w}" style="border:1px solid #ddd;border-radius:3px;display:block">'
                    f'</a><div style="font-size:9px;color:#999;margin-top:1px">{label}</div></td>')
        return f'<td style="text-align:center;color:#ccc;font-size:0.8em">—</td>'

    # ── Build HTML rows ────────────────────────────────────────────────────────
    html_rows = []
    for row_num, r in enumerate(records, 1):
        bg = "white" if row_num % 2 == 0 else "#fafafa"
        if r["sel_rank"]:
            bg = "#f0f7ff"
        seq_html = "".join(
            f'<span style="color:#c0392b;font-weight:bold">{aa}</span>' if aa == "C" else aa
            for aa in r["seq"]
        )
        cf_tooltip = ""
        cf_dg_disp = r["dg_cf"]
        if r["cf_clashed"]:
            nc = r["nc_cf"]
            cf_tooltip = f' title="High dG from ColabFold multimer (n_contacts={nc}). AF3 value is more reliable."'
            cf_dg_disp = f"⚠ {r['dg_cf']}"
        pk = r["pymol_key"]
        cells = [
            f'<td style="text-align:center;font-weight:bold;font-size:0.9em">{row_num}</td>',
            f'<td style="text-align:center">{rank_badge(r["sel_rank"])}</td>',
            f'<td style="font-size:0.72em;white-space:nowrap" title="{r["basename"]}">{r["basename"][:38]}</td>',
            f'<td style="font-family:monospace;font-size:0.66em;word-break:break-all;min-width:265px">{seq_html}</td>',
            f'<td style="text-align:center">{r["T"]}</td>',
            img_cell(pk, "complex", "complex", 160),
            img_cell(pk, "binder",  "binder",  120),
            f'<td style="text-align:center;background:{bg_score(r["mpnn_score"])}">{r["mpnn_score"]}</td>',
            f'<td style="text-align:center;font-size:0.82em">{r["mpnn_gscore"]}</td>',
            f'<td style="text-align:center;font-size:0.82em">{r["seq_rec"]}</td>',
            f'<td style="text-align:center;background:{bg_plddt(r["plddt"])}">{r["plddt"]}</td>',
            f'<td style="text-align:center">{r["pae_mean"]}</td>',
            f'<td style="text-align:center">{r["ptm"]}</td>',
            f'<td style="text-align:center;background:{bg_rmsd(r["rmsd"])}">{r["rmsd"]}</td>',
            f'<td style="text-align:center;background:{bg_rmsd(r["irmsd"])}">{r["irmsd"]}</td>',
            f'<td style="text-align:center;background:{bg_dockq(r["dockq"])}">{r["dockq"]}</td>',
            f'<td style="font-size:0.70em;white-space:nowrap">{r["ss_bonds"]}</td>',
            f'<td style="text-align:right;background:{bg_dg(r["dg_cf"], r["cf_clashed"])}"{cf_tooltip}>{cf_dg_disp}</td>',
            f'<td style="text-align:center">{r["hb_cf"]}</td>',
            f'<td style="text-align:right">{r["bsa_cf"]}</td>',
            f'<td style="text-align:right">{r["sc_cf"]}</td>',
            f'<td style="text-align:center">{r["nc_cf"]}</td>',
            f'<td style="text-align:right;background:{bg_dg(r["dg_af3"])}">{r["dg_af3"]}</td>',
            f'<td style="text-align:center">{r["hb_af3"]}</td>',
            f'<td style="text-align:right">{r["bsa_af3"]}</td>',
            f'<td style="text-align:right">{r["sc_af3"]}</td>',
            f'<td style="text-align:center">{r["nc_af3"]}</td>',
        ]
        html_rows.append(f'<tr style="background:{bg}">' + "".join(cells) + "</tr>")

    # ── Native reference rows ──────────────────────────────────────────────────
    n_dg_cf  = fmt(nat_cf.get("pyrosetta_binding_dG",""))
    n_hb_cf  = fmti(nat_cf.get("pyrosetta_interface_hbonds",""))
    n_bsa_cf = fmt(nat_cf.get("bsa",""))
    n_sc_cf  = fmt(nat_cf.get("pyrosetta_interface_sc",""))
    n_nc_cf  = nat_cf.get("n_contacts","")
    n_dg_a   = fmt(nat_af3.get("pyrosetta_binding_dG",""))
    n_hb_a   = fmti(nat_af3.get("pyrosetta_interface_hbonds",""))
    n_bsa_a  = fmt(nat_af3.get("bsa",""))
    n_sc_a   = fmt(nat_af3.get("pyrosetta_interface_sc",""))
    n_nc_a   = nat_af3.get("n_contacts","")

    nat_row = f"""<tr style="background:#fef9e7;border-bottom:3px solid #f39c12;border-top:3px solid #f39c12">
  <td style="text-align:center;font-weight:bold">WT</td>
  <td>—</td>
  <td style="font-size:0.8em">6A95 chain B (Dc1a toxin) — native</td>
  <td style="font-family:monospace;font-size:0.66em">SAKDGDVEGPAGCKK<span style="color:#c0392b;font-weight:bold">C</span>YDVE<span style="color:#c0392b;font-weight:bold">C</span>DSGE<span style="color:#c0392b;font-weight:bold">CC</span>QKQYLWYKWRPLD<span style="color:#c0392b;font-weight:bold">C</span>R<span style="color:#c0392b;font-weight:bold">C</span>LKSGFFSSKC<span style="color:#c0392b;font-weight:bold">VC</span>RDV</td>
  <td>—</td>
  <td style="text-align:center;color:#aaa;font-size:0.8em">—</td><td style="text-align:center;color:#aaa;font-size:0.8em">—</td>
  <td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td>
  <td style="text-align:center;background:#c8f7c5">0.00</td>
  <td style="text-align:center;background:#c8f7c5">0.00</td>
  <td style="text-align:center;background:#c8f7c5">1.00</td>
  <td style="font-size:0.7em">4 SS bonds</td>
  <td style="text-align:right;background:{bg_dg(n_dg_cf)}">{n_dg_cf}</td>
  <td style="text-align:center">{n_hb_cf}</td><td style="text-align:right">{n_bsa_cf}</td>
  <td style="text-align:right">{n_sc_cf}</td><td style="text-align:center">{n_nc_cf}</td>
  <td style="text-align:right;background:{bg_dg(n_dg_a)}">{n_dg_a}</td>
  <td style="text-align:center">{n_hb_a}</td><td style="text-align:right">{n_bsa_a}</td>
  <td style="text-align:right">{n_sc_a}</td><td style="text-align:center">{n_nc_a}</td>
</tr>"""

    n_total  = len(records)
    n_sel    = sum(1 for r in records if r["sel_rank"])
    n_folded = sum(1 for r in records if r["fold_status"] == "done")
    n_ros_af3= sum(1 for r in records if r["dg_af3"] != "—")
    n_ros_cf = sum(1 for r in records if r["dg_cf"] != "—")
    n_clashed= sum(1 for r in records if r["cf_clashed"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8">
<title>All MPNN Binder Candidates – Full Results (3 Temperatures)</title>
<style>
  body {{ font-family:'Segoe UI',Arial,sans-serif; font-size:12px; margin:20px; background:#f5f6fa; }}
  h1 {{ color:#2c3e50; margin-bottom:4px; }}
  .sub {{ color:#7f8c8d; margin-bottom:14px; font-size:13px; }}
  table {{ border-collapse:collapse; width:100%; box-shadow:0 2px 8px rgba(0,0,0,.12); background:white; }}
  th,td {{ border:1px solid #ddd; padding:4px 6px; }}
  tr:hover {{ background:#eaf4fc !important; }}
  .stats {{ background:white; padding:8px 14px; border-radius:6px; display:flex; gap:20px;
            box-shadow:0 1px 4px rgba(0,0,0,.1); margin-bottom:14px; flex-wrap:wrap; font-size:12px; }}
  .stats b {{ color:#2c3e50; }}
  .legend {{ display:flex; gap:12px; margin:10px 0; flex-wrap:wrap; align-items:center; font-size:11px; }}
  .leg {{ display:flex; align-items:center; gap:4px; }}
  .box {{ width:16px; height:11px; border:1px solid #999; border-radius:2px; }}
  .note {{ font-size:11px; color:#555; margin-top:14px; max-width:1400px; line-height:1.6; }}
  caption {{ caption-side:top; font-weight:bold; font-size:13px; text-align:left; padding:6px 0; color:#2c3e50; }}
  thead th {{ position:sticky; top:0; z-index:1; }}
  @media print {{
    @page {{ size:A2 landscape; margin:6mm; }}
    body {{ font-size:8px; margin:0; background:white; -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
    .stats,.legend {{ display:none; }}
    table {{ box-shadow:none; font-size:7.5px; }}
    th,td {{ padding:2px 3px; border:1px solid #bbb; }}
    thead th {{ position:static; }}
    img {{ max-width:100px !important; }}
  }}
</style>
</head>
<body>
<h1>All MPNN Binder Candidates — Merged 3-Temperature Results</h1>
<p class="sub">
  <b>{n_total}</b> MPNN-designed sequences against 6A95 NavPaS–Dc1a interface.<br>
  AF3-folded: <b>{n_folded}</b> | PyRosetta AF3-merged: <b>{n_ros_af3}</b> |
  PyRosetta ColabFold: <b>{n_ros_cf}</b> | Selection top-N: <b>{n_sel}</b>
</p>
<div class="stats">
  <span><b>Total:</b> {n_total}</span>
  <span><b>AF3-folded:</b> {n_folded}</span>
  <span><b>PyRosetta AF3:</b> {n_ros_af3}</span>
  <span><b>PyRosetta CF:</b> {n_ros_cf}</span>
  <span><b>CF clashed (⚠):</b> {n_clashed}</span>
  <span><b>Selection ranked:</b> {n_sel}</span>
</div>
<div class="legend">
  <b>Colour key:</b>
  <div class="leg"><div class="box" style="background:#c8f7c5"></div>Very good</div>
  <div class="leg"><div class="box" style="background:#d5f5e3"></div>Good</div>
  <div class="leg"><div class="box" style="background:#fff3cd"></div>Moderate</div>
  <div class="leg"><div class="box" style="background:#fde8d8"></div>Poor</div>
  <div class="leg"><div class="box" style="background:#f8d7da"></div>Bad</div>
  <div class="leg"><div class="box" style="background:#e8d5f0"></div>⚠ CF clashed</div>
  <div class="leg" style="margin-left:16px">Top-N: <span style="background:#f0f7ff;padding:1px 6px;border:1px solid #aad4f5;border-radius:3px">blue tint</span></div>
</div>
<div style="overflow-x:auto">
<table>
<caption>All {n_total} MPNN sequences (3 temperatures) with PyRosetta &amp; AF3 metrics</caption>
<thead>
<tr style="background:#2c3e50;color:white;text-align:center">
  <th rowspan="2">#</th><th rowspan="2">Sel.<br>Rank</th>
  <th rowspan="2">Basename</th>
  <th rowspan="2">MPNN Sequence <span style="font-weight:normal;font-size:0.8em">(Cys red)</span></th>
  <th rowspan="2">T</th>
  <th colspan="2" style="background:#2e4053">Structures</th>
  <th colspan="3" style="background:#1a5276">MPNN Scores</th>
  <th colspan="3" style="background:#154360">AF3 Quality</th>
  <th colspan="4" style="background:#4a235a">Structural Similarity</th>
  <th colspan="5" style="background:#145a32">PyRosetta – ColabFold Multimer</th>
  <th colspan="5" style="background:#4a235a">PyRosetta – AF3 Merged</th>
</tr>
<tr style="background:#34495e;color:white;text-align:center;font-size:0.80em">
  <th style="background:#2e4053">AF3 Complex</th><th style="background:#2e4053">Binder</th>
  <th style="background:#1a5276">Score</th><th style="background:#1a5276">Global</th><th style="background:#1a5276">Seq Rec</th>
  <th style="background:#154360">pLDDT</th><th style="background:#154360">PAE (Å)</th><th style="background:#154360">pTM</th>
  <th style="background:#4a235a">RMSD (Å)</th><th style="background:#4a235a">iRMSD (Å)</th>
  <th style="background:#4a235a">DockQ</th><th style="background:#4a235a">SS bonds</th>
  <th style="background:#145a32">ΔG (REU)</th><th style="background:#145a32">H-bonds</th>
  <th style="background:#145a32">BSA (Å²)</th><th style="background:#145a32">Shape</th><th style="background:#145a32">Contacts</th>
  <th style="background:#4a235a">ΔG (REU)</th><th style="background:#4a235a">H-bonds</th>
  <th style="background:#4a235a">BSA (Å²)</th><th style="background:#4a235a">Shape</th><th style="background:#4a235a">Contacts</th>
</tr>
</thead>
<tbody>
{nat_row}
{"".join(html_rows)}
</tbody>
</table>
</div>
<p class="note">
  <b>Notes:</b>
  MPNN Score = per-sequence score (lower = more confident). Seq Rec = sequence recovery vs. native.<br>
  pLDDT from AlphaFold Server (AF3 monomer) best-model pLDDT.<br>
  RMSD/iRMSD = Cα after superposing on native NavPaS (6A95 chain A). DockQ = pseudo-DockQ.<br>
  ΔG in Rosetta Energy Units (REU). ⚠ ColabFold ΔG &gt;1000 REU = clashed multimer fold — use AF3 ΔG for decisions.<br>
  <b>6A95 PDBePISA (Interface A–B):</b> BSA = 2298.8 Å² | H-bonds ≥ 16 | Salt bridges: 9 | ΔG solvation = −6.9 kcal/mol.<br>
  PyRosetta native reference: ΔG = {n_dg_cf} REU (CF) / {n_dg_a} REU (AF3) | BSA = {n_bsa_cf} Å² | H-bonds = {n_hb_cf} | Shape = {n_sc_cf}.
</p>
</body>
</html>"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    with open(out_html, "w") as f:
        f.write(html)
    print(f"HTML → {out_html}")

    print(f"\nStats: {n_total} total | {n_folded} folded | {n_ros_af3} AF3-PyRosetta | "
          f"{n_ros_cf} CF-PyRosetta | {n_clashed} clashed CF | {n_sel} sel-ranked")
    print("\nTop-ranked designs:")
    print(f"{'#':<4} {'Sel':>4} {'Basename':<38} {'T':<4} {'pLDDT':<7} {'RMSD':<6} {'dG_AF3':>10} {'HbAF3':>6}")
    print("-"*90)
    for i, r in enumerate(records, 1):
        if r["sel_rank"]:
            print(f"{i:<4} {r['sel_rank']:>4} {r['basename'][:36]:<38} {r['T']:<4} "
                  f"{r['plddt']:<7} {r['rmsd']:<6} {r['dg_af3']:>10} {r['hb_af3']:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
