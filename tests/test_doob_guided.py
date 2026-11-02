"""Unit tests for the A-4 guided sampler (CPU, tiny stubs).

The load-bearing test is zero-guidance degeneration: with hnet=None the
guided loop must be bit-identical to the reference sampler -- guidance adds
no RNG calls, so any divergence means the loop was not copied faithfully.
"""
import torch
import torch.nn as nn

from diffcsp.pl_modules.diffusion_w_type import MAX_ATOMIC_NUM, CSPDiffusion
from dpo.doob.guided_sampler import sample_guided
from dpo.doob.model import HValueNet
from tests.test_doob import _batch, _tiny_diffusion_stub


def test_zero_guidance_is_bit_identical_to_reference():
    stub = _tiny_diffusion_stub()
    batch = _batch()
    torch.manual_seed(11)
    traj0, _ = CSPDiffusion.sample(stub, batch, step_lr=5e-6)
    torch.manual_seed(11)
    final, stats = sample_guided(stub, batch, hnet=None, step_lr=5e-6)
    for k in ("frac_coords", "lattices", "atom_types"):
        assert torch.equal(final[k], traj0[k])
    assert stats == {}


class _ConstHNet(nn.Module):
    """g identically constant => all input gradients exactly zero."""

    def __init__(self):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(0.7))

    def forward(self, t, atom_types, frac_coords, lattices, num_atoms, batch):
        # depends on inputs only through a 0-multiplied term so autograd
        # yields exact zeros
        z = (frac_coords.sum() + lattices.sum() + atom_types.sum()) * 0.0
        return self.c.expand(num_atoms.numel()) + z


def test_constant_h_matches_no_guidance():
    """grad log h = 0 => guided path must equal the unguided one bitwise."""
    stub = _tiny_diffusion_stub()
    batch = _batch()
    torch.manual_seed(5)
    ref, _ = sample_guided(stub, batch, hnet=None, step_lr=5e-6)
    torch.manual_seed(5)
    out, _ = sample_guided(stub, batch, hnet=_ConstHNet(), step_lr=5e-6)
    for k in ("frac_coords", "lattices", "atom_types"):
        assert torch.equal(out[k], ref[k])


class _LatticePullHNet(nn.Module):
    """g = -a * ||L||^2: prefers small lattices; analytic guidance target."""

    def __init__(self, a=0.05):
        super().__init__()
        self.a = a

    def forward(self, t, atom_types, frac_coords, lattices, num_atoms, batch):
        return -self.a * lattices.pow(2).sum(dim=(1, 2))


def test_guidance_moves_lattice_toward_higher_h():
    """With h preferring small ||L||, the guided arm's final lattices shrink."""
    stub = _tiny_diffusion_stub()
    batch = _batch()
    torch.manual_seed(3)
    ref, _ = sample_guided(stub, batch, hnet=None, step_lr=5e-6)
    torch.manual_seed(3)
    out, stats = sample_guided(stub, batch, hnet=_LatticePullHNet(),
                               step_lr=5e-6, collect_stats=True)
    assert out["lattices"].pow(2).sum() < ref["lattices"].pow(2).sum()
    assert len(stats["grad_l"]) == stub.beta_scheduler.timesteps
    assert all(v >= 0 for v in stats["grad_l"])


def test_guidance_with_real_hnet_runs_and_moves_coords():
    """A real (tiny CSPNet) h-net: runs end-to-end and perturbs the output."""
    from tests.test_doob import _tiny_hnet

    stub = _tiny_diffusion_stub()
    batch = _batch()
    net = _tiny_hnet()
    # make the head non-trivial so gradients are not ~0
    with torch.no_grad():
        net.decoder.scalar_out.weight.mul_(100.0)
    torch.manual_seed(7)
    ref, _ = sample_guided(stub, batch, hnet=None, step_lr=5e-6)
    torch.manual_seed(7)
    out, _ = sample_guided(stub, batch, hnet=net, step_lr=5e-6)
    assert not torch.equal(out["frac_coords"], ref["frac_coords"])
    assert torch.isfinite(out["lattices"]).all()
    assert (out["frac_coords"] >= 0).all() and (out["frac_coords"] < 1).all()


def test_empty_channels_disable_guidance_bitwise():
    """channels='' must equal hnet=None exactly (gating correctness)."""
    from tests.test_doob import _tiny_hnet

    stub = _tiny_diffusion_stub()
    batch = _batch()
    net = _tiny_hnet()
    with torch.no_grad():
        net.decoder.scalar_out.weight.mul_(100.0)
    torch.manual_seed(9)
    ref, _ = sample_guided(stub, batch, hnet=None, step_lr=5e-6)
    torch.manual_seed(9)
    out, _ = sample_guided(stub, batch, hnet=net, step_lr=5e-6, channels="")
    for k in ("frac_coords", "lattices", "atom_types"):
        assert torch.equal(out[k], ref[k])


# ---------------------------------------------------------- twisted sampler
def test_twisted_k1_and_no_hnet_match_reference():
    """K=1 (with a real hnet) and hnet=None must both be bit-identical to
    the reference sampler -- twisting consumes no extra RNG in either case."""
    from dpo.doob.twisted_sampler import sample_twisted
    from tests.test_doob import _tiny_hnet

    stub = _tiny_diffusion_stub()
    batch = _batch()
    net = _tiny_hnet()   # construct BEFORE seeding (its init consumes RNG)
    torch.manual_seed(21)
    ref, _ = sample_guided(stub, batch, hnet=None, step_lr=5e-6)
    torch.manual_seed(21)
    out1, _ = sample_twisted(stub, batch, hnet=net, n_candidates=1)
    torch.manual_seed(21)
    out2, _ = sample_twisted(stub, batch, hnet=None, n_candidates=8)
    for k in ("frac_coords", "lattices", "atom_types"):
        assert torch.equal(out1[k], ref[k])
        assert torch.equal(out2[k], ref[k])


def test_twisted_pull_moves_lattice_no_runaway():
    from dpo.doob.twisted_sampler import sample_twisted

    stub = _tiny_diffusion_stub()
    batch = _batch()
    torch.manual_seed(23)
    ref, _ = sample_twisted(stub, batch, hnet=None, n_candidates=8)
    torch.manual_seed(23)
    out, st = sample_twisted(stub, batch, hnet=_LatticePullHNet(a=0.5),
                             n_candidates=8, collect_stats=True)
    assert out["lattices"].pow(2).sum() < ref["lattices"].pow(2).sum()
    assert out["lattices"].abs().max() < 10 * ref["lattices"].abs().max()
    assert len(st["ess_k"]) > 0 and all(0 < e <= 1.0 + 1e-6 for e in st["ess_k"])


class _LatticePushHNet(_LatticePullHNet):
    """Adversarial h: 'bigger lattice is better' -- the pathology that made
    guidance-form sampling explode. Twisting must stay bounded."""

    def forward(self, t, atom_types, frac_coords, lattices, num_atoms, batch):
        return +self.a * lattices.pow(2).sum(dim=(1, 2))


def test_twisted_adversarial_push_stays_bounded():
    from dpo.doob.twisted_sampler import sample_twisted

    stub = _tiny_diffusion_stub()
    batch = _batch()
    torch.manual_seed(29)
    ref, _ = sample_twisted(stub, batch, hnet=None, n_candidates=8)
    torch.manual_seed(29)
    out, _ = sample_twisted(stub, batch, hnet=_LatticePushHNet(a=5.0),
                            n_candidates=8)
    # grows (it prefers big cells) but stays within the reference kernel's
    # reach -- no runaway, unlike the guidance form
    assert out["lattices"].abs().max() < 3 * ref["lattices"].abs().max()
    assert torch.isfinite(out["lattices"]).all()
