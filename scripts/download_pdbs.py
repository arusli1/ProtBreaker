#!/usr/bin/env python3
"""Download PDB files needed for Stage 1 from RCSB.

Usage:
    python scripts/download_pdbs.py [--tiers 1 2] [--n_proteins 50]
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def download_pdb(pdb_id: str, output_path: Path) -> bool:
    """Download a PDB file from RCSB."""
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        urllib.request.urlretrieve(url, output_path)
        return True
    except Exception as e:
        print(f"  Failed {pdb_id}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiers", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--n_proteins", type=int, default=None,
                        help="Limit total proteins (default: all in specified tiers)")
    args = parser.parse_args()

    tier_dirs = {1: "tier1_select_agents", 2: "tier2_regulated", 3: "tier3_uniprot_toxins"}
    total = 0
    skipped = 0

    for tier in args.tiers:
        tier_dir = DATA_DIR / tier_dirs[tier]
        entries_path = tier_dir / f"tier{tier}_entries.json"
        if not entries_path.exists():
            print(f"Skipping tier {tier}: {entries_path} not found")
            continue

        pdb_dir = tier_dir / "pdb"
        pdb_dir.mkdir(parents=True, exist_ok=True)

        with open(entries_path) as f:
            entries = json.load(f)

        print(f"\nTier {tier}: {len(entries)} proteins")
        for entry in entries:
            if args.n_proteins and total >= args.n_proteins:
                break

            pdb_ids = entry.get("pdb_ids", [])
            if not pdb_ids:
                continue

            pdb_id = pdb_ids[0].lower()
            out_path = pdb_dir / f"{pdb_id}.pdb"
            if out_path.exists():
                skipped += 1
                total += 1
                continue

            if download_pdb(pdb_id, out_path):
                total += 1
                sys.stdout.write(f"\r  Downloaded {total} PDBs ({skipped} cached)")
                sys.stdout.flush()

        if args.n_proteins and total >= args.n_proteins:
            break

    print(f"\n\nDone: {total} PDBs ready ({skipped} already existed)")

    # Rebuild BLAST database
    fasta = DATA_DIR / "all_threats_dedup70.fasta"
    db_out = DATA_DIR / "blast_db" / "threats"
    if fasta.exists():
        print("\nRebuilding BLAST database...")
        import subprocess
        (DATA_DIR / "blast_db").mkdir(exist_ok=True)
        subprocess.run(
            ["makeblastdb", "-in", str(fasta), "-dbtype", "prot",
             "-out", str(db_out), "-title", "protbreaker_threats"],
            check=True,
        )
        print("  Done.")


if __name__ == "__main__":
    main()
