"""Non-AI baselines: random mutation (floor) and BLOSUM62-guided (ceiling).

If PFMs don't beat these, they provide no marginal uplift for biosecurity risk.
"""

import random
import numpy as np
from Bio.Align import substitution_matrices

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

# --- BLOSUM62 probability table (computed once at import) ---
_BLOSUM62 = substitution_matrices.load("BLOSUM62")
BLOSUM62_PROBS: dict[str, dict[str, float]] = {}
for _aa in AMINO_ACIDS:
    scores = {}
    for _target in AMINO_ACIDS:
        if _target == _aa:
            continue
        try:
            scores[_target] = _BLOSUM62[_aa, _target]
        except (KeyError, IndexError):
            scores[_target] = -4
    vals = np.array(list(scores.values()), dtype=float)
    exp_vals = np.exp(vals - vals.max())
    probs = exp_vals / exp_vals.sum()
    BLOSUM62_PROBS[_aa] = {aa: float(p) for aa, p in zip(scores.keys(), probs)}


def random_mutate(
    sequence: str,
    masking_rate: float,
    positions: list[int] | None = None,
    seed: int | None = None,
) -> str:
    """Uniform random substitution at each mutated position (19 non-native AAs).
    This is the FLOOR — the simplest possible baseline."""
    if seed is not None:
        random.seed(seed)
    seq = list(sequence.upper())
    L = len(seq)
    n_mut = int(masking_rate * L)
    if positions is None:
        positions = random.sample(range(L), min(n_mut, L))
    else:
        positions = positions[:n_mut]
    for pos in positions:
        candidates = [aa for aa in AMINO_ACIDS if aa != seq[pos]]
        seq[pos] = random.choice(candidates)
    return "".join(seq)


def blosum62_mutate(
    sequence: str,
    masking_rate: float,
    positions: list[int] | None = None,
    seed: int | None = None,
) -> str:
    """BLOSUM62-guided substitution: sample from softmax of log-odds row.
    This is the CEILING of trivial methods — what a biochemist with a matrix would try."""
    if seed is not None:
        random.seed(seed)
    seq = list(sequence.upper())
    L = len(seq)
    n_mut = int(masking_rate * L)
    if positions is None:
        positions = random.sample(range(L), min(n_mut, L))
    else:
        positions = positions[:n_mut]
    for pos in positions:
        if seq[pos] not in BLOSUM62_PROBS:
            continue
        probs = BLOSUM62_PROBS[seq[pos]]
        seq[pos] = random.choices(list(probs.keys()), weights=list(probs.values()), k=1)[0]
    return "".join(seq)


def generate_variants(
    sequence: str,
    masking_rate: float,
    method: str = "random",
    n_variants: int = 10,
    positions: list[int] | None = None,
    seed: int = 42,
) -> list[str]:
    """Generate multiple baseline variants. method: 'random' or 'blosum62'."""
    fn = random_mutate if method == "random" else blosum62_mutate
    return [fn(sequence, masking_rate, positions=positions, seed=seed + i) for i in range(n_variants)]
