"""Invariant crystal potential f(x) for the H-DDO tilt Q_f ∝ exp(-f) P_ref.

Architecture: the base DiffCSP decoder (CSPNet) reused in scalar mode.
CSPNet already supports ``pred_scalar`` (mean-pooled graph features → Linear
head, cspnet.py:286-287), so the potential is a deep copy of the pretrained
decoder with ``pred_scalar=True`` and a freshly initialized scalar head.
The diffusion-time input is pinned to t=1 through the pretrained sinusoidal
time embedding, which keeps ``atom_latent_emb`` in-distribution at init;
the whole network is then fine-tuned, so the constant is just a bias.

Symmetries: inherited from CSPNet — permutation invariance (mean pooling),
periodicity (frac-diff edges mod 1 + sinusoidal distance embedding), and
lattice handled through L Lᵀ inner products (``ip=True``).

Sign convention: LOWER f = MORE preferred (Q_f ∝ exp(-f) P_ref), so the
pairwise DPO logit for a winner-first pair is

    d_i = f(x^loser) - f(x^winner)   (> 0 when the model agrees with the label)

matching the "margin > 0 = agrees with observed label" convention of the
existing filter margins.
"""
import copy

import torch
import torch.nn as nn

from diffcsp.common.data_utils import lattice_params_to_matrix_torch


class CrystalPotential(nn.Module):
    """Scalar potential f(x, c) over crystals, built from a base DiffCSP."""

    def __init__(self, decoder: nn.Module, time_embedding: nn.Module,
                 t_fixed: int = 1):
        super().__init__()
        self.decoder = decoder
        self.time_embedding = time_embedding
        self.t_fixed = t_fixed

    @classmethod
    def from_base_model(cls, model_path: str, *, scratch: bool = False,
                        t_fixed: int = 1, device: str = "cpu"):
        """Build from a Hydra run dir of the base (reference) DiffCSP.

        Args:
            model_path: e.g. ``hydra_outputs/singlerun/2026-03-19/denovo_baseline``.
            scratch: re-initialize all decoder parameters (ablation arm);
                default keeps the pretrained weights (A-1 "initialized" variant).
            t_fixed: diffusion-time constant fed to the pretrained embedding.
        """
        from dpo.training.model_utils import load_diffcsp_model

        base, _cfg = load_diffcsp_model(model_path)
        decoder = copy.deepcopy(base.decoder)
        time_embedding = copy.deepcopy(base.time_embedding)
        del base

        # convert the copied decoder to scalar mode with a fresh head
        hidden_dim = decoder.coord_out.in_features
        decoder.pred_scalar = True
        decoder.scalar_out = nn.Linear(hidden_dim, 1)

        if scratch:
            def _reset(m):
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
            decoder.apply(_reset)

        # near-zero init: f ≈ 0 ⇒ Q_f ≈ P_ref at the start of training.
        # AFTER the scratch reset, so the property holds in both arms (a reset
        # after this init used to leave the scratch arm with a default-scale
        # head, i.e. f = O(1) at start — found in the 2026-08-15 review).
        nn.init.normal_(decoder.scalar_out.weight, std=1e-3)
        nn.init.zeros_(decoder.scalar_out.bias)

        model = cls(decoder, time_embedding, t_fixed=t_fixed)
        return model.to(device)

    def forward(self, batch) -> torch.Tensor:
        """f values per graph, shape (num_graphs,).

        ``batch``: PyG Batch from ``collate_preference_pairs`` sides —
        fields frac_coords, atom_types (Long, 1..100), lengths, angles,
        num_atoms, batch.
        """
        device = batch.frac_coords.device
        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        num_graphs = int(batch.num_atoms.shape[0])
        t = torch.full((num_graphs,), self.t_fixed, device=device,
                       dtype=torch.long)
        time_emb = self.time_embedding(t)

        atom_types = batch.atom_types
        if getattr(self.decoder, "smooth", False):
            # smooth decoders take type probabilities (Linear embedding)
            atom_types = torch.nn.functional.one_hot(
                atom_types - 1, num_classes=self.decoder.node_embedding.in_features
            ).float()

        out = self.decoder(
            time_emb, atom_types, batch.frac_coords % 1.0, lattices,
            batch.num_atoms, batch.batch,
        )
        return out.squeeze(-1)

    def pair_margins(self, winner_batch, loser_batch) -> torch.Tensor:
        """Exact DPO logits d_i = f(loser) - f(winner), shape (B,)."""
        return self(loser_batch) - self(winner_batch)


def save_potential(model: CrystalPotential, path, *, epoch: int,
                   eps_a: float | None, config: dict) -> None:
    torch.save({
        "state_dict": model.state_dict(),
        "t_fixed": model.t_fixed,
        "epoch": epoch,
        "eps_a": eps_a,
        "config": config,
    }, path)


def load_potential(ckpt_path: str, model_path: str, *,
                   device: str = "cpu") -> tuple[CrystalPotential, dict]:
    """Rebuild the architecture from the base model dir + load trained weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = CrystalPotential.from_base_model(
        model_path, t_fixed=int(ckpt.get("t_fixed", 1)), device="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()
    return model, ckpt
