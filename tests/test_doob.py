"""Unit tests for src/dpo/doob (A-1 h-net + A-2 trajectory fork). All CPU.

The parity test is the load-bearing one: sample_with_trajectory must consume
the RNG stream exactly as CSPDiffusion.sample does (including the unused
corrector draws), so the recorded bank's final structures are the reference
process's own samples, and the later zero-guidance smoke of A-4 has a
meaningful baseline.
"""
import math
import types

import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

from diffcsp.pl_modules.cspnet import CSPNet
from diffcsp.pl_modules.diffusion_w_type import MAX_ATOMIC_NUM, CSPDiffusion
from dpo.doob.model import HValueNet
from dpo.doob.reference_sampler import sample_with_trajectory


# ------------------------------------------------------------------ stubs
class _TinyDecoder(nn.Module):
    """Deterministic decoder with the CSPNet call signature and output shapes."""

    def __init__(self, latent_dim=8):
        super().__init__()
        self.lin_x = nn.Linear(3 + latent_dim, 3)
        self.lin_l = nn.Linear(9 + latent_dim, 9)
        self.lin_t = nn.Linear(MAX_ATOMIC_NUM + latent_dim, MAX_ATOMIC_NUM)

    def forward(self, t_emb, atom_types, frac_coords, lattices, num_atoms, node2graph):
        t_node = t_emb[node2graph]
        pred_x = self.lin_x(torch.cat([frac_coords, t_node], dim=-1))
        pred_t = self.lin_t(torch.cat([atom_types, t_node], dim=-1))
        l_flat = lattices.reshape(lattices.shape[0], 9)
        pred_l = self.lin_l(torch.cat([l_flat, t_emb], dim=-1)).reshape(-1, 3, 3)
        return pred_l, pred_x, pred_t


def _tiny_diffusion_stub(T=8, latent_dim=8):
    """An nn.Module quacking like CSPDiffusion for the sample() code path."""
    m = nn.Module()
    m.decoder = _TinyDecoder(latent_dim)
    m.time_embedding = nn.Embedding(T + 1, latent_dim)
    m.keep_coords = False
    m.keep_lattice = False

    lin = torch.linspace(1e-3, 5e-2, T + 1, dtype=torch.float32)
    beta = types.SimpleNamespace()
    beta.timesteps = T
    beta.betas = lin
    beta.alphas = 1.0 - lin
    beta.alphas_cumprod = torch.cumprod(1.0 - lin, dim=0)
    beta.sigmas = torch.sqrt(lin)
    sigma = types.SimpleNamespace()
    sigma.sigmas = torch.linspace(5e-3, 0.5, T + 1)
    sigma.sigmas_norm = torch.ones(T + 1)
    sigma.sigma_begin = 0.5
    m.beta_scheduler = beta
    m.sigma_scheduler = sigma
    return m


def _batch(num_atoms=(4, 6), seed=0):
    torch.manual_seed(seed)
    datas = [Data(num_atoms=torch.LongTensor([n]), num_nodes=n)
             for n in num_atoms]
    return Batch.from_data_list(datas)


# ------------------------------------------------------- A-2: parity + records
def test_fork_matches_original_sampler():
    """Same seed => bit-identical final state vs CSPDiffusion.sample."""
    stub = _tiny_diffusion_stub()
    batch = _batch()

    torch.manual_seed(123)
    traj0, _stack = CSPDiffusion.sample(stub, batch, step_lr=5e-6)
    torch.manual_seed(123)
    final, records = sample_with_trajectory(
        stub, batch, step_lr=5e-6, record_ts=[2, 5, 8])

    assert torch.equal(final["frac_coords"], traj0["frac_coords"])
    assert torch.equal(final["lattices"], traj0["lattices"])
    assert torch.equal(final["atom_types"], traj0["atom_types"])
    assert final["atom_types"].shape[-1] == MAX_ATOMIC_NUM  # continuous kept

    ts = [r["t"] for r in records]
    assert ts == [8, 5, 2]  # recorded in production order T -> 1
    for r in records:
        assert r["atom_types"].shape == (batch.num_nodes, MAX_ATOMIC_NUM)
        assert r["frac_coords"].shape == (batch.num_nodes, 3)
        assert r["lattices"].shape == (batch.num_graphs, 3, 3)
        assert (r["frac_coords"] >= 0).all() and (r["frac_coords"] < 1).all()


def test_fork_records_match_original_trajectory():
    """Recorded intermediate states equal the original's traj[t] states."""
    stub = _tiny_diffusion_stub()
    batch = _batch()

    torch.manual_seed(7)
    _traj0, stack = CSPDiffusion.sample(stub, batch, step_lr=5e-6)
    T = stub.beta_scheduler.timesteps
    torch.manual_seed(7)
    _final, records = sample_with_trajectory(
        stub, batch, step_lr=5e-6, record_ts=[3, 6])

    # stack index 0 is t=T (stacked T..0), so t maps to index T - t
    for r in records:
        idx = T - r["t"]
        assert torch.equal(r["frac_coords"], stack["all_frac_coords"][idx])
        assert torch.equal(r["lattices"], stack["all_lattices"][idx])


def test_fork_rejects_keep_flags():
    stub = _tiny_diffusion_stub()
    stub.keep_lattice = True
    with pytest.raises(ValueError):
        sample_with_trajectory(stub, _batch(), record_ts=[1])


# ------------------------------------------------------------- A-1: h-net
def _tiny_hnet(latent_dim=16, hidden_dim=16):
    torch.manual_seed(0)
    decoder = CSPNet(hidden_dim=hidden_dim, latent_dim=latent_dim,
                     num_layers=1, edge_style="fc", smooth=True,
                     pred_type=True, pred_scalar=True)
    nn.init.normal_(decoder.scalar_out.weight, std=1e-3)
    nn.init.zeros_(decoder.scalar_out.bias)
    time_embedding = nn.Embedding(1001, latent_dim)
    return HValueNet(decoder, time_embedding)


def _noisy_state(seed=0, num_atoms=(4, 6)):
    torch.manual_seed(seed)
    batch = _batch(num_atoms)
    n = int(batch.num_nodes)
    g = int(batch.num_graphs)
    t = torch.randint(1, 1001, (g,))
    types_c = torch.randn(n, MAX_ATOMIC_NUM)
    coords = torch.rand(n, 3)
    latt = torch.eye(3).expand(g, 3, 3) * 4.0 + 0.1 * torch.randn(g, 3, 3)
    return batch, t, types_c, coords, latt


def test_hnet_positive_and_near_one_at_init():
    net = _tiny_hnet()
    batch, t, types_c, coords, latt = _noisy_state()
    g = net(t, types_c, coords, latt, batch.num_atoms, batch.batch)
    assert g.shape == (batch.num_graphs,)
    assert g.abs().max().item() < 0.1        # g = log h ~= 0 at init
    assert (net.h(t, types_c, coords, latt, batch.num_atoms, batch.batch) > 0).all()


def test_hnet_periodic_in_coordinates():
    """Integer per-atom shifts of fractional coords leave g unchanged (torus)."""
    net = _tiny_hnet()
    batch, t, types_c, coords, latt = _noisy_state(seed=1)
    g0 = net(t, types_c, coords, latt, batch.num_atoms, batch.batch)
    torch.manual_seed(2)
    shift = torch.randint(-3, 4, coords.shape).float()
    g1 = net(t, types_c, coords + shift, latt, batch.num_atoms, batch.batch)
    assert torch.allclose(g0, g1, atol=1e-5)


def test_hnet_grad_log_h_periodic():
    """The guidance field grad_x g is periodic too (what A-4 consumes)."""
    net = _tiny_hnet()
    batch, t, types_c, coords, latt = _noisy_state(seed=3)

    def grad_at(x):
        xg = x.clone().requires_grad_(True)
        g = net(t, types_c, xg, latt, batch.num_atoms, batch.batch)
        return torch.autograd.grad(g.sum(), xg)[0]

    g0 = grad_at(coords)
    g1 = grad_at(coords + torch.ones_like(coords))
    assert torch.allclose(g0, g1, atol=1e-5)


def test_hnet_deterministic_forward():
    net = _tiny_hnet()
    batch, t, types_c, coords, latt = _noisy_state(seed=4)
    a = net(t, types_c, coords, latt, batch.num_atoms, batch.batch)
    b = net(t, types_c, coords, latt, batch.num_atoms, batch.batch)
    assert torch.equal(a, b)
