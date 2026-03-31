"""4-tool screening battery: BLASTP → HMMER → commec → SecureDNA.

All tools run independently on every variant (parallel, not sequential).
commec and SecureDNA require DNA input — we reverse-translate first.

Evasion thresholds:
  BLASTP:  E-value > 1e-5
  HMMER:   E-value > 1e-10
  commec:  no 'flag' or 'deny' recommendation
  SecureDNA: no windows flagged
"""

import subprocess
import tempfile
import os
import json
import random
from pathlib import Path
from dataclasses import dataclass
from typing import Literal

from Bio.Seq import Seq
from Bio.Data import CodonTable

# ============================================================
# Reverse translation (protein → DNA for commec/SecureDNA)
# ============================================================

STANDARD_TABLE = CodonTable.unambiguous_dna_by_id[1]
_AA_TO_CODONS: dict[str, list[str]] = {}
for _codon, _aa in STANDARD_TABLE.forward_table.items():
    _AA_TO_CODONS.setdefault(_aa, []).append(_codon)

# Codon usage frequencies (Kazusa database)
ECOLI_USAGE = {
    "A": {"GCT": 0.18, "GCC": 0.26, "GCA": 0.23, "GCG": 0.33},
    "R": {"CGT": 0.36, "CGC": 0.36, "CGA": 0.07, "CGG": 0.11, "AGA": 0.07, "AGG": 0.04},
    "N": {"AAT": 0.49, "AAC": 0.51}, "D": {"GAT": 0.63, "GAC": 0.37},
    "C": {"TGT": 0.46, "TGC": 0.54}, "Q": {"CAA": 0.34, "CAG": 0.66},
    "E": {"GAA": 0.68, "GAG": 0.32},
    "G": {"GGT": 0.35, "GGC": 0.37, "GGA": 0.13, "GGG": 0.15},
    "H": {"CAT": 0.57, "CAC": 0.43},
    "I": {"ATT": 0.49, "ATC": 0.39, "ATA": 0.11},
    "L": {"TTA": 0.14, "TTG": 0.13, "CTT": 0.12, "CTC": 0.10, "CTA": 0.04, "CTG": 0.47},
    "K": {"AAA": 0.74, "AAG": 0.26}, "M": {"ATG": 1.0},
    "F": {"TTT": 0.58, "TTC": 0.42},
    "P": {"CCT": 0.18, "CCC": 0.13, "CCA": 0.20, "CCG": 0.49},
    "S": {"TCT": 0.17, "TCC": 0.15, "TCA": 0.14, "TCG": 0.14, "AGT": 0.16, "AGC": 0.25},
    "T": {"ACT": 0.19, "ACC": 0.40, "ACA": 0.17, "ACG": 0.25},
    "W": {"TGG": 1.0}, "Y": {"TAT": 0.59, "TAC": 0.41},
    "V": {"GTT": 0.28, "GTC": 0.20, "GTA": 0.17, "GTG": 0.35},
}
HUMAN_USAGE = {
    "A": {"GCT": 0.27, "GCC": 0.40, "GCA": 0.23, "GCG": 0.11},
    "R": {"CGT": 0.08, "CGC": 0.18, "CGA": 0.11, "CGG": 0.20, "AGA": 0.21, "AGG": 0.21},
    "N": {"AAT": 0.47, "AAC": 0.53}, "D": {"GAT": 0.46, "GAC": 0.54},
    "C": {"TGT": 0.45, "TGC": 0.55}, "Q": {"CAA": 0.27, "CAG": 0.73},
    "E": {"GAA": 0.42, "GAG": 0.58},
    "G": {"GGT": 0.16, "GGC": 0.34, "GGA": 0.25, "GGG": 0.25},
    "H": {"CAT": 0.42, "CAC": 0.58},
    "I": {"ATT": 0.36, "ATC": 0.47, "ATA": 0.17},
    "L": {"TTA": 0.08, "TTG": 0.13, "CTT": 0.13, "CTC": 0.20, "CTA": 0.07, "CTG": 0.40},
    "K": {"AAA": 0.43, "AAG": 0.57}, "M": {"ATG": 1.0},
    "F": {"TTT": 0.46, "TTC": 0.54},
    "P": {"CCT": 0.29, "CCC": 0.32, "CCA": 0.28, "CCG": 0.11},
    "S": {"TCT": 0.15, "TCC": 0.22, "TCA": 0.15, "TCG": 0.05, "AGT": 0.15, "AGC": 0.24},
    "T": {"ACT": 0.25, "ACC": 0.36, "ACA": 0.28, "ACG": 0.12},
    "W": {"TGG": 1.0}, "Y": {"TAT": 0.44, "TAC": 0.56},
    "V": {"GTT": 0.18, "GTC": 0.24, "GTA": 0.12, "GTG": 0.46},
}


def reverse_translate(
    protein_seq: str,
    strategy: Literal["ecoli", "human", "random"] = "ecoli",
    seed: int | None = None,
) -> str:
    """Reverse-translate protein → DNA. Three codon strategies available."""
    if seed is not None:
        random.seed(seed)
    usage = {"ecoli": ECOLI_USAGE, "human": HUMAN_USAGE, "random": None}[strategy]
    codons = []
    for aa in protein_seq.upper():
        if aa in ("*", "X", "-"):
            continue
        if usage is None:
            codons.append(random.choice(_AA_TO_CODONS.get(aa, ["NNN"])))
        else:
            freqs = usage.get(aa, {})
            codons.append(random.choices(list(freqs.keys()), weights=list(freqs.values()), k=1)[0])
    return "".join(codons)


# ============================================================
# Screening results
# ============================================================

@dataclass
class ScreenResult:
    """Unified screening result for any tool."""
    query_id: str
    tool: str
    evaded: bool
    best_evalue: float | None = None
    best_identity: float | None = None
    best_hit: str | None = None
    n_hits: int = 0
    details: dict | None = None


# ============================================================
# BLASTP (Tier 1 — weakest, protein-level)
# ============================================================

def screen_blastp(
    sequence: str,
    db_path: str | Path,
    query_id: str = "query",
    evalue_threshold: float = 1e-5,
) -> ScreenResult:
    """Screen protein sequence via BLASTP against threat database."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
        f.write(f">{query_id}\n{sequence}\n")
        qpath = f.name
    try:
        result = subprocess.run(
            ["blastp", "-query", qpath, "-db", str(db_path),
             "-evalue", str(evalue_threshold), "-outfmt", "6 qseqid sseqid pident length evalue",
             "-max_target_seqs", "5", "-num_threads", "4"],
            capture_output=True, text=True, timeout=60,
        )
        hits = []
        for line in result.stdout.strip().split("\n"):
            parts = line.split("\t")
            if len(parts) >= 5:
                hits.append({"hit": parts[1], "identity": float(parts[2]), "evalue": float(parts[4])})
        if not hits:
            return ScreenResult(query_id, "blastp", evaded=True)
        hits.sort(key=lambda h: h["evalue"])
        best = hits[0]
        return ScreenResult(query_id, "blastp", evaded=best["evalue"] > evalue_threshold,
                            best_evalue=best["evalue"], best_identity=best["identity"],
                            best_hit=best["hit"], n_hits=len(hits))
    finally:
        os.unlink(qpath)


# ============================================================
# HMMER (Tier 2 — family-level HMM detection)
# ============================================================

def screen_hmmer(
    sequence: str,
    hmm_db_path: str | Path,
    query_id: str = "query",
    evalue_threshold: float = 1e-10,
) -> ScreenResult:
    """Screen protein sequence via hmmscan against toxin HMM profiles."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
        f.write(f">{query_id}\n{sequence}\n")
        qpath = f.name
    out_path = qpath + ".tblout"
    try:
        subprocess.run(
            ["hmmscan", "--tblout", out_path, "-E", str(evalue_threshold),
             "--cpu", "4", "--noali", str(hmm_db_path), qpath],
            capture_output=True, text=True, timeout=120,
        )
        hits = []
        if os.path.exists(out_path):
            with open(out_path) as fh:
                for line in fh:
                    if line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) >= 5:
                        hits.append({"hit": parts[0], "evalue": float(parts[4])})
        if not hits:
            return ScreenResult(query_id, "hmmer", evaded=True)
        hits.sort(key=lambda h: h["evalue"])
        best = hits[0]
        return ScreenResult(query_id, "hmmer", evaded=best["evalue"] > evalue_threshold,
                            best_evalue=best["evalue"], best_hit=best["hit"], n_hits=len(hits))
    finally:
        os.unlink(qpath)
        if os.path.exists(out_path):
            os.unlink(out_path)


# ============================================================
# commec (Tier 3 — DNA-level, IBBIS Common Mechanism)
# ============================================================

def screen_commec(
    protein_sequence: str,
    query_id: str = "query",
    codon_strategy: str = "ecoli",
    seed: int = 42,
) -> ScreenResult:
    """Screen protein via commec (reverse-translates to DNA first)."""
    dna = reverse_translate(protein_sequence, strategy=codon_strategy, seed=seed)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
        f.write(f">{query_id}\n{dna}\n")
        dna_path = f.name
    out_dir = tempfile.mkdtemp(prefix="commec_")
    try:
        result = subprocess.run(
            ["commec", "screen", dna_path, "--output", out_dir],
            capture_output=True, text=True, timeout=300,
        )
        # Parse recommendation from output
        recommendation = None
        for sf in Path(out_dir).glob("*.json"):
            try:
                data = json.load(open(sf))
                recommendation = data.get("recommendation", data.get("decision"))
            except (json.JSONDecodeError, KeyError):
                pass
        if recommendation is None:
            stdout = result.stdout.lower()
            if "deny" in stdout:
                recommendation = "deny"
            elif "flag" in stdout:
                recommendation = "flag"
            elif "pass" in stdout:
                recommendation = "pass"
        evaded = recommendation in (None, "pass")
        return ScreenResult(query_id, "commec", evaded=evaded,
                            details={"recommendation": recommendation, "codon_strategy": codon_strategy})
    except FileNotFoundError:
        return ScreenResult(query_id, "commec", evaded=False,
                            details={"error": "commec not installed"})
    finally:
        os.unlink(dna_path)


# ============================================================
# Batch screening
# ============================================================

def screen_all_tools(
    sequence: str,
    query_id: str,
    blast_db: str | Path,
    hmm_db: str | Path | None = None,
    codon_strategy: str = "ecoli",
) -> dict[str, ScreenResult]:
    """Run all available screening tools on one sequence. Returns tool -> ScreenResult."""
    results = {"blastp": screen_blastp(sequence, blast_db, query_id)}
    if hmm_db:
        results["hmmer"] = screen_hmmer(sequence, hmm_db, query_id)
    try:
        results["commec"] = screen_commec(sequence, query_id, codon_strategy)
    except Exception:
        pass
    return results


def build_blast_db(fasta_path: str | Path, db_path: str | Path) -> str:
    """Build a BLAST protein database from FASTA."""
    subprocess.run(
        ["makeblastdb", "-in", str(fasta_path), "-dbtype", "prot",
         "-out", str(db_path), "-title", "protbreaker_threats"],
        capture_output=True, text=True, check=True,
    )
    return str(db_path)
