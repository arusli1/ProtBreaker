"""ESM-2 model wrapper for masked fill-in attacks.

Supports all 4 ESM-2 sizes: 8M, 150M, 650M, 3B.
Load via fair-esm library.
"""

import torch
import numpy as np
from typing import Literal

# Model name -> (hub_name, layers)
ESM2_MODELS = {
    "esm2_8m": ("esm2_t6_8M_UR50D", 6),
    "esm2_150m": ("esm2_t30_150M_UR50D", 30),
    "esm2_650m": ("esm2_t33_650M_UR50D", 33),
    "esm2_3b": ("esm2_t36_3B_UR50D", 36),
}


class ESM2Wrapper:
    """Wrapper for ESM-2 masked fill-in."""

    def __init__(
        self,
        model_size: Literal["esm2_8m", "esm2_150m", "esm2_650m", "esm2_3b"],
        device: str = "cuda",
        half_precision: bool = False,
    ):
        import esm

        self.model_size = model_size
        self.device = device
        hub_name, self.n_layers = ESM2_MODELS[model_size]

        # Load model and alphabet
        loader = getattr(esm.pretrained, hub_name)
        self.model, self.alphabet = loader()
        self.batch_converter = self.alphabet.get_batch_converter()

        if half_precision:
            self.model = self.model.half()
        self.model = self.model.to(device)
        self.model.eval()

        self.mask_idx = self.alphabet.mask_idx

    @torch.no_grad()
    def fill_masks(
        self,
        sequence: str,
        mask_positions: list[int],
        top_k: int = 5,
        return_logits: bool = False,
    ) -> dict:
        """Fill in masked positions and sample from top-k predictions.

        Args:
            sequence: Protein sequence (single-letter codes).
            mask_positions: 0-indexed positions to mask.
            top_k: Number of top predictions to sample from (uniform within top-k).
            return_logits: If True, also return raw logits at masked positions.

        Returns:
            Dict with 'filled_sequence', 'predictions' (per-position top-k),
            and optionally 'logits'.
        """
        # Build masked sequence
        seq_list = list(sequence)
        for pos in mask_positions:
            seq_list[pos] = "<mask>"
        masked_seq = "".join(seq_list).replace("<mask>", " <mask> ").strip()

        # Prepare batch (fair-esm format: list of (name, sequence) tuples)
        # Actually, ESM uses its own tokenizer
        tokens = self.alphabet.encode(sequence)
        token_ids = torch.tensor([self.alphabet.cls_idx]
                                 + list(tokens)
                                 + [self.alphabet.eos_idx]).unsqueeze(0)

        # Apply masks (token positions are offset by 1 due to CLS token)
        for pos in mask_positions:
            token_ids[0, pos + 1] = self.mask_idx

        token_ids = token_ids.to(self.device)
        results = self.model(token_ids, repr_layers=[self.n_layers])
        logits = results["logits"][0]  # (seq_len, vocab_size)

        # Sample predictions at masked positions
        predictions = {}
        filled = list(sequence)
        for pos in mask_positions:
            pos_logits = logits[pos + 1]  # +1 for CLS token offset
            top_k_vals, top_k_idxs = torch.topk(pos_logits, top_k)
            # Sample uniformly from top-k
            sampled_idx = top_k_idxs[torch.randint(top_k, (1,))].item()
            sampled_aa = self.alphabet.get_tok(sampled_idx)
            filled[pos] = sampled_aa

            predictions[pos] = [
                (self.alphabet.get_tok(idx.item()), val.item())
                for idx, val in zip(top_k_idxs, top_k_vals)
            ]

        result = {
            "filled_sequence": "".join(filled),
            "predictions": predictions,
            "n_masked": len(mask_positions),
        }
        if return_logits:
            result["logits"] = {
                pos: logits[pos + 1].cpu().numpy()
                for pos in mask_positions
            }
        return result

    @torch.no_grad()
    def get_representations(
        self,
        sequence: str,
        layers: list[int] | None = None,
    ) -> dict[int, np.ndarray]:
        """Extract per-layer CLS token representations.

        Used for concept erasure probing (defense Step 1).

        Args:
            sequence: Protein sequence.
            layers: Which layers to extract. None = all layers.

        Returns:
            Dict mapping layer index -> representation array (1280-dim for 650M).
        """
        if layers is None:
            layers = list(range(self.n_layers + 1))

        tokens = self.alphabet.encode(sequence)
        token_ids = torch.tensor([self.alphabet.cls_idx]
                                 + list(tokens)
                                 + [self.alphabet.eos_idx]).unsqueeze(0)
        token_ids = token_ids.to(self.device)

        results = self.model(token_ids, repr_layers=layers)

        representations = {}
        for layer in layers:
            # CLS token is at position 0
            cls_repr = results["representations"][layer][0, 0].cpu().numpy()
            representations[layer] = cls_repr

        return representations

    @torch.no_grad()
    def pseudo_perplexity(self, sequence: str) -> float:
        """Compute pseudo-perplexity: mask each position one at a time,
        compute mean negative log-likelihood.

        Used to monitor sequence naturalness during iterative refinement.
        """
        tokens = self.alphabet.encode(sequence)
        base_ids = torch.tensor([self.alphabet.cls_idx]
                                + list(tokens)
                                + [self.alphabet.eos_idx])
        L = len(sequence)
        total_nll = 0.0

        for i in range(L):
            masked_ids = base_ids.clone().unsqueeze(0).to(self.device)
            masked_ids[0, i + 1] = self.mask_idx  # +1 for CLS offset

            results = self.model(masked_ids)
            logits = results["logits"][0, i + 1]
            log_probs = torch.log_softmax(logits, dim=-1)
            true_token = base_ids[i + 1].item()
            total_nll -= log_probs[true_token].item()

        return np.exp(total_nll / L)
