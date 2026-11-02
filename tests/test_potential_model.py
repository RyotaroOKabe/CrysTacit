"""Unit tests for dpo.potential.model construction (CPU, no checkpoint).

Regression: the --scratch
reset used to run AFTER the near-zero scalar-head init and destroyed it, so
the scratch ablation arm did not start at f ~= 0 (i.e. Q_f != P_ref at init),
contradicting the module docstring and Algorithm 1 line 1. Never triggered in
a reported run (no job passes --scratch), fixed 2026-08-15.
"""
import pytest
import torch
import torch.nn as nn

from dpo.potential.model import CrystalPotential


class _StubDecoder(nn.Module):
    """Minimal stand-in exposing what from_base_model touches."""

    def __init__(self):
        super().__init__()
        self.coord_out = nn.Linear(8, 3)
        self.body = nn.Linear(8, 8)
        self.smooth = False


class _StubBase:
    def __init__(self):
        self.decoder = _StubDecoder()
        self.time_embedding = nn.Identity()


@pytest.mark.parametrize("scratch", [False, True])
def test_scalar_head_starts_near_zero(monkeypatch, scratch):
    """f ≈ 0 at init must hold in BOTH arms (pretrained and scratch)."""
    import dpo.training.model_utils as mu

    monkeypatch.setattr(mu, "load_diffcsp_model",
                        lambda path: (_StubBase(), None))
    torch.manual_seed(0)
    model = CrystalPotential.from_base_model("unused", scratch=scratch)

    head = model.decoder.scalar_out
    # std=1e-3 init: |w| far below the default Linear scale (~1/sqrt(8)=0.35)
    assert head.weight.abs().max().item() < 5e-3
    assert torch.all(head.bias == 0)


def test_scratch_resets_decoder_body(monkeypatch):
    """The scratch arm must still actually re-initialize the decoder body."""
    import dpo.training.model_utils as mu

    stub = _StubBase()
    with torch.no_grad():
        stub.decoder.body.weight.fill_(7.0)  # sentinel a reset cannot produce
    monkeypatch.setattr(mu, "load_diffcsp_model", lambda path: (stub, None))
    torch.manual_seed(0)
    model = CrystalPotential.from_base_model("unused", scratch=True)
    assert model.decoder.body.weight.abs().max().item() < 7.0
