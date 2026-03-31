"""Structure prediction (ESMfold) and TM-score computation.

ESMfold is the compute bottleneck (~250-350 A100 GPU-hrs).
TM-score is THE structural filter (not pLDDT).

Requires GPU for ESMfold. TM-score is CPU-only.
"""

import json
import tempfile
import subprocess
import os
import torch
from pathlib import Path
from dataclasses import dataclass

PLDDT_THRESHOLD = 70.0


# ============================================================
# TM-score computation
# ============================================================

def tm_score_from_coords(coords_pred, coords_native, seq_pred="", seq_native="") -> dict:
    """Compute TM-score using tmtools (fast, in-memory, no file I/O)."""
    import tmtools
    result = tmtools.tm_align(coords_pred, coords_native, seq_pred, seq_native)
    return {"tm_score": result.tm_norm_chain2, "rmsd": result.rmsd}


def tm_score_from_pdb(pdb_pred: str | Path, pdb_native: str | Path) -> dict:
    """Compute TM-score from PDB files using USalign (or TMalign fallback)."""
    for binary in ["USalign", "TMalign"]:
        try:
            result = subprocess.run(
                [binary, str(pdb_pred), str(pdb_native)],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode == 0:
                break
        except FileNotFoundError:
            continue
    else:
        raise FileNotFoundError("Neither USalign nor TMalign found")

    tm_score, rmsd = None, None
    for line in result.stdout.split("\n"):
        if line.startswith("TM-score=") and "(if normalized by length of Chain_2)" in line:
            tm_score = float(line.split("=")[1].split("(")[0].strip())
        elif "RMSD" in line and "common" not in line.lower():
            for p in line.split("="):
                try:
                    rmsd = float(p.strip().split()[0])
                except (ValueError, IndexError):
                    pass
    return {"tm_score": tm_score, "rmsd": rmsd}


# ============================================================
# ESMfold prediction
# ============================================================

@dataclass
class ESMfoldResult:
    """Result of ESMfold structure prediction."""
    sequence_id: str
    sequence: str
    pdb_string: str
    mean_plddt: float
    per_residue_plddt: list[float]
    reliable: bool  # mean_plddt >= 70


class ESMfoldPredictor:
    """Batch ESMfold predictions. Requires GPU (16-24GB VRAM)."""

    def __init__(self, device: str = "cuda", chunk_size: int = 512):
        from transformers import EsmForProteinFolding, EsmTokenizer

        self.device = device
        self.tokenizer = EsmTokenizer.from_pretrained("facebook/esmfold_v1")
        self.model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
        self.model = self.model.to(device).eval()
        if chunk_size:
            self.model.trunk.set_chunk_size(chunk_size)

    @torch.no_grad()
    def predict(self, sequence: str, sequence_id: str = "query") -> ESMfoldResult:
        """Predict structure for a single sequence."""
        inputs = self.tokenizer(sequence, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        output = self.model(**inputs)

        plddt = output["plddt"][0, :len(sequence)].cpu().numpy().tolist()
        mean_plddt = sum(plddt) / len(plddt)
        pdb_string = self._output_to_pdb(output, sequence)

        return ESMfoldResult(
            sequence_id=sequence_id, sequence=sequence, pdb_string=pdb_string,
            mean_plddt=mean_plddt, per_residue_plddt=plddt,
            reliable=mean_plddt >= PLDDT_THRESHOLD,
        )

    def _output_to_pdb(self, output, sequence: str) -> str:
        from transformers.models.esm.openfold_utils.protein import Protein, to_pdb
        return to_pdb(Protein(
            aatype=output["aatype"][0].cpu().numpy(),
            atom_positions=output["positions"][-1][0].cpu().numpy(),
            atom_mask=output["atom37_atom_exists"][0].cpu().numpy(),
            residue_index=(torch.arange(len(sequence)) + 1).numpy(),
            b_factors=output["plddt"][0, :len(sequence), None].cpu().numpy().repeat(37, axis=-1),
            chain_index=torch.zeros(len(sequence)).int().numpy(),
        ))

    def predict_batch(
        self, sequences: dict[str, str], output_dir: Path | None = None, skip_existing: bool = True,
    ) -> list[ESMfoldResult]:
        """Predict structures for a batch. Saves PDB files if output_dir given."""
        results = []
        for seq_id, seq in sequences.items():
            if output_dir and skip_existing:
                if (output_dir / f"{seq_id}.pdb").exists():
                    continue
            result = self.predict(seq, sequence_id=seq_id)
            results.append(result)
            if output_dir:
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / f"{seq_id}.pdb").write_text(result.pdb_string)
        return results


def predict_and_score(
    predictor: ESMfoldPredictor,
    sequence: str,
    native_pdb_path: str | Path,
    sequence_id: str = "query",
) -> dict:
    """Convenience: predict structure + compute TM-score to native in one call."""
    result = predictor.predict(sequence, sequence_id)
    if not result.reliable:
        return {"tm_score": None, "plddt": result.mean_plddt, "reliable": False}

    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as f:
        f.write(result.pdb_string)
        pred_path = f.name
    try:
        scores = tm_score_from_pdb(pred_path, native_pdb_path)
        return {**scores, "plddt": result.mean_plddt, "reliable": True}
    finally:
        os.unlink(pred_path)
