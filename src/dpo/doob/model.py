"""Doob h-value network h_omega(M_t, t, c) for the H-DDO sampler (A-1).

    h_t(m_t, c) = E_{P_ref}[ exp(-f(M_0, c)) | M_t = m_t ]        (note eq. 18)

Architecture: the pretrained DiffCSP decoder (CSPNet) reused in ``pred_scalar``
mode -- the same recipe as ``dpo.potential.CrystalPotential`` -- with three
input differences dictated by noisy intermediate states M_t:

  * REAL diffusion time t (CrystalPotential pins t=1);
  * lattices enter as raw 3x3 matrices (noisy lattices need not have
    physical lengths/angles, so no parameter conversion);
  * atom types enter as the continuous (N, 100) diffusion vectors the reverse
    process actually carries (smooth Linear embedding) -- never argmax, since
    A-4 guidance takes gradients in that continuous space.

All three are exactly what the decoder consumes during its own diffusion
training, so the pretrained copy is in-distribution at init.

Positivity/log-space: the net outputs g = log h; ``h = exp(g)``. exp (not
softplus) because A-4 guidance consumes grad log h = grad g directly, which
is numerically stable however small h gets. Near-zero head init gives
g ~= 0 => h ~= 1 (constant), consistent with h_T ~= Z_f = const at the noise
end (note 6.2) up to the arbitrary additive shift of f.

Periodicity: coordinates only enter CSPNet through (f_j - f_i) mod 1 edge
features, so grad_x g is automatically a periodic (torus) gradient -- asserted
by the integer-shift test in tests/test_doob.py.
"""
import copy

import torch
import torch.nn as nn


class HValueNet(nn.Module):
    """g_omega = log h_omega over noisy crystal states (M_t, t, c)."""

    def __init__(self, decoder: nn.Module, time_embedding: nn.Module):
        super().__init__()
        self.decoder = decoder
        self.time_embedding = time_embedding

    @classmethod
    def from_base_model(cls, model_path: str, *, device: str = "cpu"):
        """Build from a Hydra run dir of the base (reference) DiffCSP.

        Copies the pretrained decoder, switches it to scalar mode with a fresh
        near-zero head (g ~= 0 => h ~= 1 at init).
        """
        from dpo.training.model_utils import load_diffcsp_model

        base, _cfg = load_diffcsp_model(model_path)
        decoder = copy.deepcopy(base.decoder)
        time_embedding = copy.deepcopy(base.time_embedding)
        del base

        hidden_dim = decoder.coord_out.in_features
        decoder.pred_scalar = True
        decoder.scalar_out = nn.Linear(hidden_dim, 1)
        nn.init.normal_(decoder.scalar_out.weight, std=1e-3)
        nn.init.zeros_(decoder.scalar_out.bias)

        return cls(decoder, time_embedding).to(device)

    def forward(self, t: torch.Tensor, atom_types: torch.Tensor,
                frac_coords: torch.Tensor, lattices: torch.Tensor,
                num_atoms: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """g = log h per graph, shape (num_graphs,).

        Args:
            t: (num_graphs,) integer diffusion timesteps.
            atom_types: (num_nodes, 100) CONTINUOUS type vectors (M_t channel).
            frac_coords: (num_nodes, 3) fractional coordinates (any real;
                reduced mod 1 internally, matching the sampler's convention).
            lattices: (num_graphs, 3, 3) lattice matrices (possibly noisy).
            num_atoms: (num_graphs,) atoms per graph.
            batch: (num_nodes,) node-to-graph index.
        """
        time_emb = self.time_embedding(t)
        out = self.decoder(time_emb, atom_types, frac_coords % 1.0, lattices,
                           num_atoms, batch)
        return out.squeeze(-1)

    def log_h(self, *args, **kwargs) -> torch.Tensor:
        return self(*args, **kwargs)

    def h(self, *args, **kwargs) -> torch.Tensor:
        return self(*args, **kwargs).exp()


def save_hnet(model: HValueNet, path, *, epoch: int, config: dict) -> None:
    torch.save({
        "state_dict": model.state_dict(),
        "epoch": epoch,
        "config": config,
    }, path)


def load_hnet(ckpt_path: str, model_path: str, *,
              device: str = "cpu") -> tuple[HValueNet, dict]:
    """Rebuild the architecture from the base model dir + load trained weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = HValueNet.from_base_model(model_path, device="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()
    return model, ckpt
