"""Phase 2 Step 1: Generate candidate structures from trained DiffCSP models.

Generates structures using both CSP (composition-conditioned) and De Novo
(unconstrained) models. Outputs raw generated data as .pt files.

Usage:
    # Generate from De Novo model
    python scripts/phase2/generate_structures.py \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --mode denovo --num_samples 10000 --batch_size 500 \
        --output_dir data/preference_pairs/stage1_magmom/raw

    # Generate from CSP model (uses test set compositions)
    python scripts/phase2/generate_structures.py \
        --model_path hydra_outputs/singlerun/2026-03-19/csp_baseline \
        --mode csp --num_samples_per_composition 20 --batch_size 500 \
        --output_dir data/preference_pairs/stage1_magmom/raw
"""
import argparse
import time
import torch
import numpy as np
from pathlib import Path
from torch_geometric.data import Data, DataLoader
from torch.utils.data import Dataset

from diffcsp.common.data_utils import chemical_symbols

# MP-20 atom count distribution (from DiffCSP paper)
MP20_NUM_ATOM_DIST = [
    0.0, 0.0021742334905660377, 0.021079009433962265,
    0.019826061320754717, 0.15271226415094338, 0.047132959905660375,
    0.08464770047169812, 0.021079009433962265, 0.07808814858490566,
    0.03434551886792453, 0.0972877358490566, 0.013303360849056603,
    0.09669811320754718, 0.02155807783018868, 0.06522700471698113,
    0.014372051886792452, 0.06703272405660378, 0.00972877358490566,
    0.053176591981132074, 0.010576356132075472, 0.08995430424528301,
]


def lattices_to_params_shape(lattices):
    """Convert lattice matrices to lengths and angles."""
    lengths = torch.sqrt(torch.sum(lattices ** 2, dim=-1))
    angles = torch.zeros_like(lengths)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        angles[..., i] = torch.clamp(
            torch.sum(lattices[..., j, :] * lattices[..., k, :], dim=-1)
            / (lengths[..., j] * lengths[..., k]),
            -1.0, 1.0,
        )
    angles = torch.arccos(angles) * 180.0 / np.pi
    return lengths, angles


class DeNovoSampleDataset(Dataset):
    """Dataset that samples random atom counts from MP-20 distribution."""

    def __init__(self, total_num, distribution=None):
        super().__init__()
        self.total_num = total_num
        self.distribution = distribution or MP20_NUM_ATOM_DIST
        self.num_atoms = np.random.choice(
            len(self.distribution), total_num, p=self.distribution
        )

    def __len__(self):
        return self.total_num

    def __getitem__(self, index):
        num_atom = self.num_atoms[index]
        return Data(
            num_atoms=torch.LongTensor([num_atom]),
            num_nodes=num_atom,
        )


class CSPSampleDataset(Dataset):
    """Dataset that reuses test set compositions for CSP generation.

    For each composition in the test set, creates multiple samples
    so the model generates different structures for the same composition.
    """

    def __init__(self, test_data_path, num_samples_per_comp=20):
        super().__init__()
        data = torch.load(test_data_path, weights_only=False)
        self.samples = []
        for entry in data:
            ga = entry['graph_arrays']
            frac_coords, atom_types, lengths, angles, edge_indices, to_jimages, num_atoms = ga
            for _ in range(num_samples_per_comp):
                self.samples.append({
                    'atom_types': torch.LongTensor(atom_types),
                    'num_atoms': num_atoms,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        s = self.samples[index]
        return Data(
            atom_types=s['atom_types'],
            num_atoms=torch.LongTensor([s['num_atoms']]),
            num_nodes=s['num_atoms'],
        )


def load_model(model_path):
    """Load trained DiffCSP model from Hydra output directory."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import hydra as hydra_lib

    model_path = Path(model_path).resolve()

    with initialize_config_dir(str(model_path), version_base="1.1"):
        cfg = compose(config_name="hparams")

        # Find best checkpoint
        ckpts = list(model_path.glob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {model_path}")

        ckpt_epochs = np.array(
            [int(c.stem.split("-")[0].split("=")[1]) for c in ckpts]
        )
        ckpt = str(ckpts[ckpt_epochs.argsort()[-1]])
        print(f"Loading checkpoint: {ckpt}")

        # Instantiate model from config, then load state dict manually
        # (PL 2.6 load_from_checkpoint + PyTorch 2.10 weights_only=True
        # doesn't work with omegaconf-containing checkpoints)
        model = hydra_lib.utils.instantiate(
            cfg.model,
            optim=cfg.optim,
            data=cfg.data,
            logging=cfg.logging,
            _recursive_=False,
        )
        ckpt_data = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_data["state_dict"], strict=False)

        try:
            model.lattice_scaler = torch.load(
                model_path / "lattice_scaler.pt", weights_only=False
            )
            model.scaler = torch.load(
                model_path / "prop_scaler.pt", weights_only=False
            )
        except Exception:
            pass

    return model, cfg


def generate_diffusion(loader, model, step_lr):
    """Run diffusion sampling."""
    frac_coords = []
    num_atoms = []
    atom_types = []
    lattices = []

    device = next(model.parameters()).device
    for batch in loader:
        batch = batch.to(device)
        outputs, _ = model.sample(batch, step_lr=step_lr)
        frac_coords.append(outputs["frac_coords"].detach().cpu())
        num_atoms.append(outputs["num_atoms"].detach().cpu())
        atom_types.append(outputs["atom_types"].detach().cpu())
        lattices.append(outputs["lattices"].detach().cpu())

    frac_coords = torch.cat(frac_coords, dim=0)
    num_atoms = torch.cat(num_atoms, dim=0)
    atom_types = torch.cat(atom_types, dim=0)
    lattices = torch.cat(lattices, dim=0)
    lengths, angles = lattices_to_params_shape(lattices)

    # De Novo model outputs atom type logits (N, MAX_ATOMIC_NUM);
    # convert to integer indices (1-indexed, matching chemical_symbols)
    if atom_types.dim() == 2:
        atom_types = atom_types.argmax(dim=-1) + 1

    return frac_coords, atom_types, lattices, lengths, angles, num_atoms


def main():
    parser = argparse.ArgumentParser(description="Generate structures from DiffCSP")
    parser.add_argument("--model_path", required=True, help="Path to Hydra output dir")
    parser.add_argument("--mode", required=True, choices=["csp", "denovo"])
    parser.add_argument("--num_samples", type=int, default=10000,
                        help="Total samples for De Novo mode")
    parser.add_argument("--num_samples_per_composition", type=int, default=20,
                        help="Samples per composition for CSP mode")
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--step_lr", type=float, default=-1,
                        help="Step LR for sampling (-1 for recommended)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dpo_checkpoint", default=None,
                        help="Optional: DPO checkpoint to apply on top of baseline")
    parser.add_argument("--test_data", default="data/pretrain/mp_20/test_sym.pt",
                        help="Test data for CSP mode compositions")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading model from {args.model_path}...")
    model, cfg = load_model(args.model_path)

    # Optionally load DPO-finetuned weights
    if args.dpo_checkpoint:
        ckpt = torch.load(args.dpo_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"Applied DPO checkpoint: {args.dpo_checkpoint} "
              f"(epoch={ckpt.get('epoch', '?')})")

    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()

    # Default step_lr
    if args.step_lr < 0:
        if args.mode == "denovo":
            args.step_lr = 5e-6
        else:
            args.step_lr = 1e-5
    print(f"Using step_lr={args.step_lr}")

    # Create dataset
    if args.mode == "denovo":
        dataset = DeNovoSampleDataset(args.num_samples)
        print(f"De Novo mode: generating {args.num_samples} structures")
    else:
        dataset = CSPSampleDataset(args.test_data, args.num_samples_per_composition)
        print(f"CSP mode: {len(dataset)} samples "
              f"({args.num_samples_per_composition} per composition)")

    loader = DataLoader(dataset, batch_size=args.batch_size)

    # Generate
    print("Generating structures...")
    start = time.time()
    with torch.no_grad():
        frac_coords, atom_types, lattices, lengths, angles, num_atoms = \
            generate_diffusion(loader, model, args.step_lr)
    elapsed = time.time() - start
    print(f"Generated {num_atoms.size(0)} structures in {elapsed:.1f}s")

    # Save
    out_file = output_dir / f"generated_{args.mode}.pt"
    torch.save({
        "mode": args.mode,
        "model_path": str(args.model_path),
        "step_lr": args.step_lr,
        "frac_coords": frac_coords,
        "num_atoms": num_atoms,
        "atom_types": atom_types,
        "lengths": lengths,
        "angles": angles,
        "lattices": lattices,
    }, out_file)
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()
