#!/usr/bin/env python3
import os
import sys
import glob
import argparse

# Find fasta files: optionally scope to outputs/<subdir> or all outputs
def get_fasta_files(output_subdir=None):
    if output_subdir:
        pattern = f"outputs/{output_subdir.rstrip('/')}/**/*.fa"
    else:
        pattern = "outputs/**/*.fa"
    return glob.glob(pattern, recursive=True)

def main():
    parser = argparse.ArgumentParser(description="Rank ProteinMPNN designs by score, output top 10 for RoseTTAFold")
    parser.add_argument(
        "--output-subdir",
        help="Scope to outputs/<subdir> only (e.g. beta_designs_run_004). Default: rank all outputs.",
    )
    parser.add_argument(
        "-o", "--output-fasta",
        default="top_10_mpnn_designs.fasta",
        help="Output FASTA path (default: top_10_mpnn_designs.fasta)",
    )
    parser.add_argument(
        "-n", "--top-n",
        type=int,
        default=10,
        help="Number of top designs to keep (default: 10)",
    )
    args = parser.parse_args()

    fasta_files = get_fasta_files(args.output_subdir)
    results = []

    for file in fasta_files:
        with open(file, 'r') as f:
            lines = f.readlines()
        # ProteinMPNN FASTA format: Line 0/1: Native; Line 2/3, 4/5, etc: Designs
        for i in range(2, len(lines), 2):
            header = lines[i].strip()
            sequence = lines[i+1].strip()
            try:
                parts = header.split(',')
                score_part = [p for p in parts if 'score' in p][0]
                score = float(score_part.split('=')[1])
            except (IndexError, ValueError):
                continue
            results.append({
                'pdb': file.replace('.fa', ''),
                'id': header.split()[0],
                'score': score,
                'seq': sequence
            })

    if not results:
        print("No designs found.", file=sys.stderr)
        return 1

    # Sort by score (lowest is best)
    results.sort(key=lambda x: x['score'])
    top = results[: args.top_n]

    print(f"{'PDB':<15} {'Design ID':<20} {'Score':<10}")
    print("-" * 45)
    for res in top:
        print(f"{res['pdb']:<15} {res['id']:<20} {res['score']:<10.4f}")

    with open(args.output_fasta, "w") as out:
        for res in top:
            out.write(f"{res['id']}, score={res['score']}\n{res['seq']}\n")
    print(f"\nWrote top {len(top)} to {args.output_fasta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


