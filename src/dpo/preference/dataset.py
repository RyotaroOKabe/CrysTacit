"""Preference pair dataset for DPO training.

Loads preference pairs generated in Phase 2 and converts them to
PyG Data objects suitable for the DiffCSP diffusion model.
"""
import torch
from pathlib import Path
from torch.utils.data import Dataset
from torch_geometric.data import Data

from diffcsp.common.data_utils import chemical_symbols


class PreferencePairDataset(Dataset):
    """Dataset of (winner, loser) crystal structure pairs.

    Each item returns a tuple of (winner_data, loser_data) as PyG Data objects.
    """

    def __init__(self, pairs_path: str):
        """Load preference pairs from .pt file.

        Args:
            pairs_path: Path to pairs file (e.g., train_denovo_magmom.pt).
        """
        data = torch.load(pairs_path, weights_only=False)
        self.pairs = data["pairs"]
        self.mode = data.get("mode", "unknown")
        self.property_name = data.get("property", "unknown")
        self.num_pairs = len(self.pairs)

    def __len__(self):
        return self.num_pairs

    def __getitem__(self, index):
        pair = self.pairs[index]

        winner_data = self._crystal_to_data(pair["winner_crystal"])
        loser_data = self._crystal_to_data(pair["loser_crystal"])

        # Pass margin metadata if available (for adaptive T sampling)
        margin = pair.get("margin", None)
        if margin is not None:
            winner_data.margin = torch.tensor([margin], dtype=torch.float)
            loser_data.margin = torch.tensor([margin], dtype=torch.float)

        return winner_data, loser_data

    @staticmethod
    def _crystal_to_data(crystal):
        """Convert crystal dict to PyG Data object."""
        frac_coords = torch.Tensor(crystal["frac_coords"])
        atom_types = torch.LongTensor(crystal["atom_types"])
        lengths = torch.Tensor(crystal["lengths"]).view(1, -1)
        angles = torch.Tensor(crystal["angles"]).view(1, -1)
        num_atoms = len(crystal["atom_types"])

        data = Data(
            frac_coords=frac_coords,
            atom_types=atom_types,
            lengths=lengths,
            angles=angles,
            num_atoms=torch.LongTensor([num_atoms]),
            num_nodes=num_atoms,
        )
        # S1-1 (constrained DPO): attach spacegroup ONLY when the crystal dict
        # carries it, so ConstrainedDPODiffusionWrapper can read batch.spacegroup
        # (LongTensor shape (1,) per graph -> (num_graphs,) after batching, matching
        # diffcsp.pl_data.dataset and crystal_family.proj_k_to_spacegroup indexing).
        # Absent spacegroup => byte-identical Data to the pre-change schema, so
        # existing unconstrained runs are unaffected (non-breaking by construction).
        sg = crystal.get("spacegroup")
        if sg is not None:
            data.spacegroup = torch.LongTensor([int(sg)])
        return data


def collate_preference_pairs(batch):
    """Custom collate for preference pair batches.

    Takes a list of (winner_data, loser_data) tuples and returns
    two separate PyG Batch objects.
    """
    from torch_geometric.data import Batch

    winners = [item[0] for item in batch]
    losers = [item[1] for item in batch]

    winner_batch = Batch.from_data_list(winners)
    loser_batch = Batch.from_data_list(losers)

    return winner_batch, loser_batch
