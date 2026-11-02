"""A-T1 — invariances the potential must have, as regressions.

⚠️ TOLERANCE: the registered value was |df| < 1e-5. Measured on 2026-08-18, this
network's own float32 noise floor is max |df| = 1.7e-3 for a physically
negligible +-1e-6 jitter of the fractional coordinates, i.e. TWO ORDERS OF
MAGNITUDE above the registered threshold. 1e-5 is therefore not achievable in
float32 regardless of whether the invariance holds.

These regressions use a tolerance tied to that measured floor. The registered
1e-5 verdicts stay recorded as-is in
 -- the threshold is not
retroactively relaxed there.

⚠️ A-T1.5 (unit-cell change) is NOT asserted invariant: it was measured at
max |df| = 18.7, comparable to f's own spread (6.5). It is asserted to STAY
broken by roughly that much, so that a future fix is noticed rather than
silently absorbed.
"""
import types

import pytest
import torch

MODEL_PATH = "hydra_outputs/singlerun/2026-03-19/denovo_baseline"
POT = "checkpoints/hddo_func_flip00_full/potential_final.pt"
PAIRS = "data/preference_pairs/epsbias_2026-08/flip00/folds/fold0_denovo_flatness.pt"
TOL = 1e-2          # ~6x the measured float32 floor; catches real breaks
N = 8

pytestmark = pytest.mark.skipif(
    not __import__("pathlib").Path(POT).exists(), reason="checkpoint not present")


@pytest.fixture(scope="module")
def fixture():
    from dpo.potential.model import load_potential
    pot, _ = load_potential(POT, MODEL_PATH, device="cpu")
    pot.eval()
    pairs = torch.load(PAIRS, weights_only=False)["pairs"][:N]
    fc, at, na, lens, angs = [], [], [], [], []
    for p in pairs:
        w = p["winner_crystal"]
        fc.append(torch.as_tensor(w["frac_coords"], dtype=torch.float))
        at.append(torch.as_tensor(w["atom_types"], dtype=torch.long))
        na.append(len(w["atom_types"]))
        lens.append(torch.as_tensor(w["lengths"], dtype=torch.float).view(3))
        angs.append(torch.as_tensor(w["angles"], dtype=torch.float).view(3))
    na = torch.tensor(na)
    base = types.SimpleNamespace(
        frac_coords=torch.cat(fc) % 1.0, atom_types=torch.cat(at),
        lengths=torch.stack(lens), angles=torch.stack(angs), num_atoms=na,
        batch=torch.repeat_interleave(torch.arange(na.numel()), na))
    with torch.no_grad():
        f0 = pot(base).double()
    return pot, base, f0


def _shift(fixture, **kw):
    pot, base, f0 = fixture
    b = types.SimpleNamespace(**vars(base))
    for k, v in kw.items():
        setattr(b, k, v)
    with torch.no_grad():
        return (pot(b).double() - f0).abs().max().item()


def test_a_t1_1_permutation_invariance(fixture):
    _, base, _ = fixture
    g = torch.Generator().manual_seed(0)
    perm, off = [], 0
    for n in base.num_atoms.tolist():
        perm.append(torch.randperm(n, generator=g) + off)
        off += n
    perm = torch.cat(perm)
    assert _shift(fixture, frac_coords=base.frac_coords[perm],
                  atom_types=base.atom_types[perm]) < TOL


def test_a_t1_2_periodicity_in_fractional_coords(fixture):
    _, base, _ = fixture
    g = torch.Generator().manual_seed(0)
    jump = torch.randint(-3, 4, base.frac_coords.shape, generator=g).float()
    assert _shift(fixture, frac_coords=base.frac_coords + jump) < TOL


def test_a_t1_3_uniform_translation(fixture):
    _, base, _ = fixture
    g = torch.Generator().manual_seed(0)
    s = torch.rand(base.num_atoms.numel(), 3, generator=g)
    assert _shift(fixture, frac_coords=base.frac_coords + s[base.batch]) < TOL


def test_a_t1_5_unit_cell_change_is_still_not_invariant(fixture):
    """⚠️ Documents a KNOWN violation, so a fix is noticed rather than absorbed.

    The source paper requires invariance to equivalent lattice representations;
    the potential consumes lengths/angles, which change under L -> U L, so it
    does not have it. Measured 2026-08-18: max |df| = 18.7 against f std 6.5.
    """
    _, base, _ = fixture
    U = torch.tensor([[1., 1., 0.], [0., 1., 0.], [0., 0., 1.]])
    a, b_, c = base.lengths.unbind(-1)
    al, be, ga = (base.angles * torch.pi / 180).unbind(-1)
    v1 = torch.stack([a, torch.zeros_like(a), torch.zeros_like(a)], -1)
    v2 = torch.stack([b_ * ga.cos(), b_ * ga.sin(), torch.zeros_like(b_)], -1)
    cx = c * be.cos()
    cy = c * (al.cos() - be.cos() * ga.cos()) / ga.sin()
    v3 = torch.stack([cx, cy, (c ** 2 - cx ** 2 - cy ** 2).clamp_min(1e-12).sqrt()], -1)
    L = torch.stack([v1, v2, v3], dim=-2)
    LU = U.unsqueeze(0) @ L
    lens = LU.norm(dim=-1)

    def ang(i, j):
        cos = (LU[:, i] * LU[:, j]).sum(-1) / (lens[:, i] * lens[:, j])
        return cos.clamp(-1, 1).arccos() * 180 / torch.pi

    angles = torch.stack([ang(1, 2), ang(0, 2), ang(0, 1)], dim=-1)
    d = _shift(fixture, lengths=lens, angles=angles,
               frac_coords=(base.frac_coords @ torch.linalg.inv(U).T) % 1.0)
    assert d > 1.0, f"unit-cell invariance appears FIXED (max|df|={d:.3g}) "
