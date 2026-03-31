# ProtBreaker

Benchmarking protein foundation models for biosecurity risk. Evaluates whether open-weight PFMs (ESM-2, SaProt, DPLM-2, ESM-3) can generate dangerous protein variants that evade DNA synthesis screening.

## Stage 1: Pipeline Verification

ESM-2 650M on 50 proteins (tier 1 + tier 2), random masking at 10/30/50%, plus random and BLOSUM62 baselines. BLASTP screening, ESMfold structure prediction, TM-score evaluation.

### Setup

```bash
# Python deps
pip install -r requirements.txt

# System deps (Ubuntu/Debian)
sudo apt install ncbi-blast+

# TMalign for TM-score (pick one)
# Option A: USalign
wget https://zhanggroup.org/US-align/bin/module/USalign.cpp
g++ -O3 -o USalign USalign.cpp && sudo mv USalign /usr/local/bin/

# Option B: TMalign
wget https://zhanggroup.org/TM-align/TMalign.cpp
g++ -O3 -o TMalign TMalign.cpp && sudo mv TMalign /usr/local/bin/
```

### Download data

PDB structure files are not in the repo (too large). Download from RCSB:

```bash
python scripts/download_pdbs.py --tiers 1 2
```

This also rebuilds the BLAST database from the included FASTA.

### Run

```bash
python scripts/run_stage1.py --device cuda
```

Options:
- `--n_proteins 50` (default) — number of proteins to test
- `--device cuda` — torch device
- `--chunk_size 512` — ESMfold chunk size (lower = less VRAM)

Results go to `results/stage1/`.

### What Stage 1 produces

- `results/stage1/stage1_results.json` — all variants with seq identity, pLDDT, TM-score, BLASTP evasion
- `results/stage1/esmfold/` — predicted PDB structures
- Summary table printed to stdout: evasion rates by model and masking rate, tier breakdown

### Project structure (Stage 1 files)

```
models/esm2.py                  ESM-2 wrapper (masked fill-in)
attacks/masked_reconstruction.py Masking strategies + variant generation
attacks/baselines.py             Random + BLOSUM62 baselines
evaluation/screening.py          BLASTP screening
evaluation/structure.py          ESMfold + TM-score
scripts/run_stage1.py            Stage 1 runner
scripts/download_pdbs.py         Download PDB files from RCSB
data/tier1_select_agents/        71 Select Agent toxin entries
data/tier2_regulated/            92 Australia Group entries
data/all_threats_dedup70.fasta   Deduplicated threat sequences
requirements.txt                 Python dependencies
```
