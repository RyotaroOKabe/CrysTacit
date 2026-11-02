# CrystalPref

Learn what experts prefer in crystals from pairwise comparisons, and guide a crystal diffusion model toward it without retraining.

CrystalPref implements H-DDO, flip-aware Hölder direct distributional optimization, for the crystal diffusion model DiffCSP. Experts or a computed descriptor compare pairs of crystals. A preference potential $f$, lower for the preferred crystal, is fitted to the comparisons, and the fraction of reversed labels is estimated with a generalized Bayesian posterior. Generation is then guided by a twisted sampler.

> **Status:** pre-release code for the manuscript "Crystal generation reveals a misalignment between expert judgment and written rules". The name, data links and citation are provisional.

## Installation

```bash
git clone <repository-url> crystalpref
cd crystalpref
pip install -e .            # core
pip install -e ".[phonon]"  # phonon case study
pip install -e ".[dev]"     # tests
```

PyTorch, PyTorch Geometric and `torch-scatter` should match your CUDA version. See the installation pages of those projects.

To rebuild the environment of the manuscript, with every version pinned (Python 3.12.12, PyTorch 2.10.0 with CUDA 12.8), run `bash env/install.sh <conda_prefix>`. Bit-identical generation needs these versions.

The generator code needs these environment variables, in the shell or in a `.env` file:

```bash
export PROJECT_ROOT=$PWD      # required; importing diffcsp changes into this folder
export HYDRA_JOBS=<folder>    # Hydra output
export WANDB_DIR=<folder>     # Weights & Biases output
```

Run the tests with `PYTHONPATH=src:. pytest tests`. Tests that need a trained checkpoint are skipped without one.

`diffcsp.pl_modules.gnn` is used only by the property models of the original DiffCSP, which this repository does not include, and it does not import under recent versions of PyTorch Geometric.

## Procedure

Paths in angle brackets are yours. The pretrained DiffCSP checkpoint is the frozen reference model.

```bash
# 1. Fit the preference potential, and estimate the fraction of reversed labels
python -m dpo.potential.train --pairs_pt <pairs.pt> --model_path <diffcsp_ckpt> --out_dir <potential> --gamma 0.3
python -m dpo.potential.score --pairs_pt <heldout.pt> --potential_ckpt <potential_ckpt> --model_path <diffcsp_ckpt> --margins_out <margins>
python -m dpo.filtering.run_flip_bayes --from_margins <margins> --out_dir <eps> --gamma 0.3 \
    --model_path <diffcsp_ckpt> --filter_ckpt <potential_ckpt> --noisy_pt <heldout.pt>

# 2. Record reference trajectories and fit the twisting network
python -m dpo.doob.record_trajectories --model_path <diffcsp_ckpt> --out_dir <bank>
python -m dpo.doob.train_hnet --bank_dir <bank> --val_dir <bank_val> --potential_ckpt <potential_ckpt> \
    --model_path <diffcsp_ckpt> --out_dir <hnet> --objective log

# 3. Generate with guidance (K = 32 proposals per step in the manuscript)
python -m dpo.doob.generate_guided --arms <label:ckpt:channels> --model_path <diffcsp_ckpt> --out_root <out>
```

Set `PYTHONPATH=src` if you did not install the package. Run `--help` on any entry point for all arguments.

### Determinism

Generation is deterministic only with deterministic algorithms enabled, cuDNN autotuning disabled and the cuBLAS workspace set before Python starts. `scripts/generate/run_deterministic.py` sets these. Batch size, total count, seed and checkpoint must also be fixed. `scripts/generate/verify_pairing.py` checks a batch.

## Layout

| Folder | Contents |
|---|---|
| `src/dpo` | potential, flip inference, twisted sampler, Diffusion-DPO baseline, phonon descriptors |
| `src/diffcsp` | the generator, adapted from DiffCSP (see `NOTICE`) |
| `src/evaluation` | win rates and statistics |
| `scripts/prepare` | build preference pairs |
| `scripts/generate` | reference generation and determinism |
| `scripts/evaluate` | scoring and the registered evaluations |
| `scripts/reproduce` | post-hoc analyses reported in the manuscript |
| `scripts/figures` | figures and the shared style |
| `tests` | unit tests |

Scripts read external data from `$CRYSTALPREF_DATA` (default `data/`) and write to `results/`.

## Manuscript figures

| Figure | Script |
|---|---|
| Fig. 2 | `scripts/figures/fig2_overview.py` (schematic, no data) |
| Fig. 4 | `scripts/figures/fig4_generality.py` |
| Fig. S1 | `scripts/figures/figS1_two_estimators.py` |
| Fig. S3 | `scripts/figures/figS3_win_rates.py` |
| Fig. S4 | `scripts/figures/figS4_f_shift.py` |

Fig. 1, Fig. 3 and Fig. S5 were produced by co-authors outside this repository, as were the band-structure scores and first-principles calculations.

## Data

Trained weights, preference pairs and result tables will be released separately: `<DOI>`. Crystal structures and labels from the Materials Project are used under CC BY 4.0. Synthesizability labels use the `theoretical` flag of the Materials Project, and no ICSD data are redistributed. Phonon data come from the sources cited in the manuscript.

## License and citation

MIT, see `LICENSE`. Third-party notices are in `NOTICE`. Please cite the manuscript, see `CITATION.cff`.
