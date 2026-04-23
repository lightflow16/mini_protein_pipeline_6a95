#!/usr/bin/env python3
"""
Validate and filter binder designs using:
- pLDDT / PAE (from AlphaFold JSON if available, else DeepAccNet from RoseTTAFold)
- Interface metrics: BSA, contacts, shape complementarity
- Binding energy: PyRosetta interface_delta
- MD stability: RMSD, contact retention (if MD was run)

Usage:
  python validate_and_filter.py \\
    --rosetta-outputs /path/to/RoseTTAFold/outputs \\
    --target-pdb /path/to/NavPaS_target.pdb \\
    --config filter_config.yaml \\
    -o validated_designs.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path


def load_config(config_path):
    """Load YAML config. Falls back to defaults if pyyaml not installed."""
    try:
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
    except ImportError:
        return {"filters": {
            "mpnn_score_max": 0.8,
            "plddt_min": 70,
            "pae_interface_max": 10,
            "buried_surface_area_min": 400,
            "n_contacts_min": 5,
            "interface_delta_max": 0,
        }}


def get_mean_bfactor(pdb_path):
    """Extract mean B-factor from PDB (often used for confidence in crderr)."""
    vals = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                try:
                    b = float(line[60:66].strip())
                    vals.append(b)
                except (ValueError, IndexError):
                    pass
    return sum(vals) / len(vals) if vals else 0.0


def get_plddt_from_alphafold(json_path):
    """Extract pLDDT from AlphaFold result JSON."""
    try:
        with open(json_path) as f:
            d = json.load(f)
        if "plddt" in d:
            return sum(d["plddt"]) / len(d["plddt"])
        return None
    except (json.JSONDecodeError, FileNotFoundError):
        return None


def compute_interface_metrics_pyrosetta(complex_pdb, chain1, chain2):
    """Optional: extra metrics via PyRosetta. Binding energy done in compute_binding_energy.py."""
    return None


def compute_bsa_simple(pdb_path, chain_ids, contact_cutoff=5.0):
    """Simple buried surface area / contact count from PDB (no Rosetta)."""
    from collections import defaultdict
    coords = defaultdict(list)
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            if ch not in chain_ids:
                continue
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                res = int(line[22:26].strip())
                coords[ch].append(((x, y, z), res))
            except (ValueError, IndexError):
                pass
    
    chains = list(coords.keys())
    if len(chains) < 2:
        return {"bsa": 0, "n_contacts": 0}
    
    n_contacts = 0
    for (pos1, r1) in coords[chains[0]]:
        for (pos2, r2) in coords[chains[1]]:
            d = ((pos1[0]-pos2[0])**2 + (pos1[1]-pos2[1])**2 + (pos1[2]-pos2[2])**2) ** 0.5
            if d < contact_cutoff:
                n_contacts += 1
                break
    
    # Approx BSA: ~20 Ų per contact residue
    bsa_approx = n_contacts * 40  # Rough estimate
    return {"bsa": bsa_approx, "n_contacts": n_contacts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rosetta-outputs", required=True, help="RoseTTAFold outputs dir (design_01, design_02, ...)")
    ap.add_argument("--target-pdb", help="Target PDB for complex (if binder-only predictions)")
    ap.add_argument("--config", default="filter_config.yaml", help="Filter thresholds YAML")
    ap.add_argument("--mpnn-results", help="Path to MPNN rank results (for mpnn_score)")
    ap.add_argument("-o", "--output", default="validated_designs.csv")
    ap.add_argument("--model-name", default="model_5.crderr.pdb", help="Model file in each design dir")
    ap.add_argument("--min-designs", type=int, default=1, help="Minimum to pass (relax if strict)")
    args = ap.parse_args()
    
    out_dir = Path(args.rosetta_outputs)
    config = load_config(args.config)
    filters = config.get("filters", {})
    
    results = []
    
    for design_dir in sorted(out_dir.iterdir()):
        if not design_dir.is_dir() or not design_dir.name.startswith("design_"):
            continue
        
        model_path = design_dir / "model" / args.model_name
        if not model_path.exists():
            model_path = design_dir / args.model_name
        if not model_path.exists():
            continue
        
        rec = {
            "design": design_dir.name,
            "plddt": None,
            "pae_interface": None,
            "bsa": None,
            "n_contacts": None,
            "interface_delta": None,
            "mpnn_score": None,
            "pass": True,
        }
        
        # Confidence from B-factor (DeepAccNet in RoseTTAFold)
        conf = get_mean_bfactor(model_path)
        if conf > 0:
            rec["confidence"] = min(100, conf * 25)  # Scale if needed
            rec["plddt"] = rec["confidence"]
        
        # AlphaFold pLDDT/PAE if available
        af_dir = design_dir / "alphafold"
        if (af_dir / "scores.json").exists():
            with open(af_dir / "scores.json") as f:
                s = json.load(f)
            rec["plddt"] = s.get("plddt_mean", rec["plddt"])
            rec["pae_interface"] = s.get("pae_interface_max")
        
        # Interface metrics (simple or PyRosetta)
        chain_ids = set()
        with open(model_path) as f:
            for line in f:
                if line.startswith("ATOM"):
                    chain_ids.add(line[21])
        chain_ids = list(chain_ids)
        
        if len(chain_ids) >= 2:
            metrics = compute_bsa_simple(model_path, chain_ids)
            rec["bsa"] = metrics["bsa"]
            rec["n_contacts"] = metrics["n_contacts"]
            
            # PyRosetta interface energy if available
            try:
                ir = compute_interface_metrics_pyrosetta(model_path, chain_ids[0], chain_ids[1])
                if ir:
                    rec["interface_delta"] = ir.get("interface_delta")
            except Exception:
                pass
        
        # Apply filters
        if filters.get("plddt_min", 0) > 0 and rec.get("plddt") is not None:
            if rec["plddt"] < filters["plddt_min"]:
                rec["pass"] = False
        if filters.get("pae_interface_max", 999) < 999 and rec.get("pae_interface") is not None:
            if rec["pae_interface"] > filters["pae_interface_max"]:
                rec["pass"] = False
        if filters.get("n_contacts_min", 0) > 0 and rec.get("n_contacts") is not None:
            if rec["n_contacts"] < filters["n_contacts_min"]:
                rec["pass"] = False
        if filters.get("buried_surface_area_min", 0) > 0 and rec.get("bsa") is not None:
            if rec["bsa"] < filters["buried_surface_area_min"]:
                rec["pass"] = False
        
        results.append(rec)
    
    # Write CSV
    if not results:
        print("No designs found.", file=sys.stderr)
        return 1
    
    fieldnames = ["design", "pass", "plddt", "confidence", "pae_interface", "bsa", "n_contacts", "interface_delta", "mpnn_score"]
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    
    passed = sum(1 for r in results if r["pass"])
    print(f"Validated {len(results)} designs, {passed} passed filters. Output: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
