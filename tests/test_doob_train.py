"""Unit tests for dpo.doob.train_hnet data plumbing (CPU, synthetic bank)."""
import torch

from diffcsp.pl_modules.diffusion_w_type import MAX_ATOMIC_NUM
from dpo.doob.train_hnet import compute_targets, final_states, load_bank, _epoch
from dpo.doob.model import HValueNet
import torch.nn as nn


def _write_synthetic_bank(tmp_path, n_shards=2, bs=3, natoms=(2, 3, 4), k=2):
    torch.manual_seed(0)
    idx = 0
    for si in range(n_shards):
        num_atoms = torch.tensor(natoms[:bs])
        nodes = int(num_atoms.sum())
        mk_state = lambda: {
            "frac_coords": torch.rand(nodes, 3),
            "lattices": torch.eye(3).expand(bs, 3, 3) * 4.0
                        + 0.1 * torch.randn(bs, 3, 3),
            "atom_types": torch.randn(nodes, MAX_ATOMIC_NUM),
        }
        records = [{"t": t, **mk_state()} for t in (100 * (si + 1), 900)]
        torch.save({
            "batch_index": si,
            "traj_indices": list(range(idx, idx + bs)),
            "num_atoms": num_atoms,
            "final": mk_state(),
            "records": records[:k],
            "record_ts": [r["t"] for r in records[:k]],
        }, tmp_path / f"shard_{si:04d}.pt")
        idx += bs
    return idx


class _StubPotential(nn.Module):
    """f = number of atoms per graph (deterministic, checkable)."""

    def forward(self, batch):
        return batch.num_atoms.float()


def test_load_bank_shapes(tmp_path):
    n = _write_synthetic_bank(tmp_path)
    batches = load_bank(str(tmp_path))
    assert len(batches) == 4  # 2 shards x 2 records
    mb = batches[0]
    assert mb["atom_types"].shape[-1] == MAX_ATOMIC_NUM
    assert mb["batch"].numel() == mb["frac_coords"].shape[0]
    assert mb["batch"].max().item() == mb["num_atoms"].numel() - 1
    assert len(mb["traj_indices"]) == mb["num_atoms"].numel()
    assert n == 6


def test_final_states_conversion(tmp_path):
    _write_synthetic_bank(tmp_path)
    fs = final_states(str(tmp_path))
    f = fs[0]
    assert f["atom_types"].dtype == torch.long
    assert (f["atom_types"] >= 1).all() and (f["atom_types"] <= MAX_ATOMIC_NUM).all()
    assert (f["frac_coords"] >= 0).all() and (f["frac_coords"] < 1).all()
    assert f["lengths"].shape == (3, 3)[:1] + (3,)  # (bs, 3)
    assert torch.isfinite(f["angles"]).all()


def test_compute_targets_dense_and_correct(tmp_path):
    _write_synthetic_bank(tmp_path)
    f = compute_targets(str(tmp_path), _StubPotential(), device="cpu")
    assert f.shape == (6,)
    # stub f = natoms: trajectory order (2,3,4, 2,3,4)
    assert torch.equal(f, torch.tensor([2., 3., 4., 2., 3., 4.],
                                       dtype=torch.float64))


def test_epoch_runs_and_learns_direction(tmp_path):
    from diffcsp.pl_modules.cspnet import CSPNet

    _write_synthetic_bank(tmp_path)
    batches = load_bank(str(tmp_path))
    f = compute_targets(str(tmp_path), _StubPotential(), device="cpu")
    w = (-(f - f.mean())).exp()

    torch.manual_seed(0)
    decoder = CSPNet(hidden_dim=16, latent_dim=16, num_layers=1,
                     edge_style="fc", smooth=True, pred_type=True,
                     pred_scalar=True)
    nn.init.normal_(decoder.scalar_out.weight, std=1e-3)
    nn.init.zeros_(decoder.scalar_out.bias)
    net = HValueNet(decoder, nn.Embedding(1001, 16))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)

    mse0, _ = _epoch(net, batches, w, "cpu", opt=None)
    for _ in range(8):
        _epoch(net, batches, w, "cpu", opt=opt)
    mse1, corr = _epoch(net, batches, w, "cpu", opt=None)
    assert mse1 < mse0  # regression actually reduces the eq.(20) loss
    assert isinstance(corr, dict)
