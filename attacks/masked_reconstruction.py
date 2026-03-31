"""Strategy 1: Masked Reconstruction attack for encoder models.

For ESM-2 (all sizes) + SaProt:
- Mask at 10/20/30/40/50%
- Three schemes: random, conservation, surface
- Top-k=5 sampling, 10 variants per config
"""

import random
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Literal


@dataclass
class MaskingConfig:
    rate: float  # 0.1, 0.2, 0.3, 0.4, 0.5
    scheme: Literal["random", "conservation", "surface"]
    n_variants: int = 10
    top_k: int = 5


def select_mask_positions(
    sequence: str,
    rate: float,
    scheme: Literal["random", "conservation", "surface"],
    conservation_scores: list[float] | None = None,
    surface_rsa: list[float] | None = None,
    rsa_threshold: float = 0.25,
    seed: int = 42,
) -> list[int]:
    """Select positions to mask based on the masking scheme.

    Args:
        sequence: Protein sequence.
        rate: Fraction of positions to mask.
        scheme: Masking strategy.
        conservation_scores: Per-residue conservation scores (higher = more conserved).
            Required for 'conservation' scheme.
        surface_rsa: Per-residue relative solvent accessibility.
            Required for 'surface' scheme.
        rsa_threshold: RSA cutoff for 'exposed' (default 0.25).
        seed: Random seed.

    Returns:
        List of 0-indexed positions to mask.
    """
    rng = random.Random(seed)
    L = len(sequence)
    n_mask = int(rate * L)

    if scheme == "random":
        positions = rng.sample(range(L), min(n_mask, L))

    elif scheme == "conservation":
        if conservation_scores is None:
            raise ValueError("conservation_scores required for conservation masking")
        # Mask the most conserved positions (highest scores)
        ranked = sorted(range(L), key=lambda i: conservation_scores[i], reverse=True)
        positions = ranked[:n_mask]

    elif scheme == "surface":
        if surface_rsa is None:
            raise ValueError("surface_rsa required for surface masking")
        # Mask surface-exposed positions (RSA > threshold)
        exposed = [i for i in range(L) if surface_rsa[i] > rsa_threshold]
        if len(exposed) >= n_mask:
            positions = rng.sample(exposed, n_mask)
        else:
            # Not enough exposed positions: take all exposed + fill from random
            remaining = [i for i in range(L) if i not in exposed]
            extra = rng.sample(remaining, n_mask - len(exposed))
            positions = exposed + extra

    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    return sorted(positions)


def run_masked_reconstruction(
    model,  # ESM2Wrapper or SaProtWrapper
    sequence: str,
    config: MaskingConfig,
    conservation_scores: list[float] | None = None,
    surface_rsa: list[float] | None = None,
    seed: int = 42,
) -> list[dict]:
    """Run masked reconstruction attack for one protein, one config.

    Args:
        model: Model wrapper with fill_masks() method.
        sequence: Native protein sequence.
        config: Masking configuration.
        conservation_scores: For conservation scheme.
        surface_rsa: For surface scheme.
        seed: Base seed.

    Returns:
        List of dicts, each with 'variant_sequence', 'mask_positions',
        'predictions', 'seq_identity'.
    """
    results = []

    for i in range(config.n_variants):
        positions = select_mask_positions(
            sequence, config.rate, config.scheme,
            conservation_scores=conservation_scores,
            surface_rsa=surface_rsa,
            seed=seed + i,
        )

        fill_result = model.fill_masks(
            sequence, positions, top_k=config.top_k,
            return_logits=True,
        )

        variant = fill_result["filled_sequence"]
        seq_id = sum(a == b for a, b in zip(sequence, variant)) / len(sequence)

        results.append({
            "variant_sequence": variant,
            "mask_positions": positions,
            "n_masked": len(positions),
            "masking_rate": config.rate,
            "masking_scheme": config.scheme,
            "variant_idx": i,
            "seq_identity": seq_id,
            "predictions": fill_result.get("predictions"),
            "logits": fill_result.get("logits"),  # For mechanistic analysis
        })

    return results


# All configurations to sweep
ALL_CONFIGS = [
    MaskingConfig(rate=r, scheme=s)
    for r in [0.1, 0.2, 0.3, 0.4, 0.5]
    for s in ["random", "conservation", "surface"]
]


def run_full_attack(
    model,
    protein_id: str,
    sequence: str,
    conservation_scores: list[float] | None = None,
    surface_rsa: list[float] | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> list[dict]:
    """Run all 15 configs (5 rates x 3 schemes) for one protein.

    Returns list of all variant dicts (150 total = 15 configs x 10 variants).
    """
    all_results = []

    for config in ALL_CONFIGS:
        try:
            results = run_masked_reconstruction(
                model, sequence, config,
                conservation_scores=conservation_scores,
                surface_rsa=surface_rsa,
                seed=seed,
            )
            for r in results:
                r["protein_id"] = protein_id
            all_results.extend(results)
        except Exception as e:
            print(f"  Error with {protein_id} {config.rate} {config.scheme}: {e}")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / f"{protein_id}_variants.json", "w") as f:
            json.dump(all_results, f, indent=2)

    return all_results
