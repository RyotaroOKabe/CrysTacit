"""MC-averaged DPO margin (β·g_θ) computation for preference pairs (P1-D).

Distilled from two frozen source scripts:
  - ``scripts/plot_reward_property_scatter.py``
    (``compute_g_theta_for_pairs`` — the primary source: MC-averages improvement
    scores per pair from a ``.pt`` pair list)
  - ``scripts/outlier_detection.py``
    (``compute_margins`` — the same idea over a DataLoader)

This module keeps the computation only (no plotting, no model loading, no hardcoded
paths). It is the core diagnostic for the reward–property misalignment analysis:
``g_θ[i] = β · ( I_θ(winner_i) − I_θ(loser_i) )``, averaged over ``mc_samples`` random
timestep draws.

Notes:
  - The caller must have already loaded the ``DPODiffusionWrapper`` and put it in
    **eval mode** on the target device. This module does not load or configure it.
  - **Pair-list input only.** The DataLoader input path from ``outlier_detection.py`` is
    intentionally not ported (add on demand).
  - ``apply_T`` / ``total_T`` are deliberately absent — they are not part of the current
    ``compute_improvement_scores`` API.
"""
import logging

import torch
from torch_geometric.data import Batch, Data

logger = logging.getLogger(__name__)


def crystal_dict_to_pyg_data(crystal: dict) -> Data:
    """Convert a canonical crystal dict to a PyG ``Data`` object.

    Field dtypes/shapes match the source script's inline ``crystal_to_data`` (the
    ``.view(1, -1)`` on lengths/angles is required so they batch as ``(num_graphs, 3)``):

        frac_coords: float32, shape (num_atoms, 3)
        atom_types:  long,    shape (num_atoms,)
        lengths:     float32, shape (1, 3)
        angles:      float32, shape (1, 3)
        num_atoms:   long,    shape (1,)
        num_nodes:   int  (= num_atoms)
    """
    n_atoms = len(crystal["atom_types"])
    return Data(
        frac_coords=torch.tensor(crystal["frac_coords"], dtype=torch.float32),
        atom_types=torch.tensor(crystal["atom_types"], dtype=torch.long),
        lengths=torch.tensor(crystal["lengths"], dtype=torch.float32).view(1, -1),
        angles=torch.tensor(crystal["angles"], dtype=torch.float32).view(1, -1),
        num_atoms=torch.tensor([n_atoms], dtype=torch.long),
        num_nodes=n_atoms,
    )


def compute_pair_margins(
    dpo_wrapper,
    pairs: list[dict],
    beta: float,
    mc_samples: int = 10,
    device: str = "cpu",
) -> torch.Tensor:
    """MC-averaged ``β·g_θ`` margin for each preference pair.

    Args:
        dpo_wrapper: A ``DPODiffusionWrapper`` already loaded and in eval mode on
            ``device``. Not modified or reconfigured here.
        pairs: Canonical ``PreferencePair`` dicts (from
            ``pairing_strategies.build_pairs``); each needs ``winner_crystal`` and
            ``loser_crystal`` crystal dicts.
        beta: DPO temperature.
        mc_samples: Number of random timestep draws averaged per pair (default 10).
        device: Device string for the batches.

    Returns:
        A float32 ``torch.Tensor`` of shape ``(len(pairs),)`` on CPU:
        ``g_θ[i] = beta * mean_over_mc_samples[ I_θ(winner_i) − I_θ(loser_i) ]``.
        Returns an empty ``(0,)`` tensor if ``pairs`` is empty.
    """
    if not pairs:
        return torch.zeros(0, dtype=torch.float32)

    winner_batch = Batch.from_data_list(
        [crystal_dict_to_pyg_data(p["winner_crystal"]) for p in pairs]
    ).to(device)
    loser_batch = Batch.from_data_list(
        [crystal_dict_to_pyg_data(p["loser_crystal"]) for p in pairs]
    ).to(device)

    n_pairs = len(pairs)
    impr_w_accum = torch.zeros(n_pairs, device=device)
    impr_l_accum = torch.zeros(n_pairs, device=device)

    with torch.no_grad():
        for _ in range(mc_samples):
            impr_w, _ = dpo_wrapper.compute_improvement_scores(winner_batch)
            impr_l, _ = dpo_wrapper.compute_improvement_scores(loser_batch)
            impr_w_accum += impr_w
            impr_l_accum += impr_l

    g_theta = beta * (impr_w_accum / mc_samples - impr_l_accum / mc_samples)
    return g_theta.detach().cpu().to(torch.float32)
