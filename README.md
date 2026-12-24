# CrysTacit

Learn what experts prefer in crystals from pairwise comparisons, and guide a crystal diffusion model toward it without retraining.

CrysTacit implements H-DDO, flip-aware Hölder direct distributional optimization, for the crystal diffusion model DiffCSP. Experts or a computed descriptor compare pairs of crystals. A preference potential $f$, lower for the preferred crystal, is fitted to the comparisons, and the fraction of reversed labels is estimated with a generalized Bayesian posterior. Generation is then guided by a twisted sampler.

**Sign convention.** The manuscript writes the learned function as a latent reward $r$, higher for the preferred crystal. The code works with its negative, the potential $f = -r$, which it minimizes, so every `f`, `f_hat` and potential value in the code and its outputs is the negative of the manuscript's $r$. Margins and percentile ranks are the same in both conventions.

> **Status:** code for the manuscript "Reward misalignment as an opportunity for materials discovery" (arXiv:2611.26186). The data will be linked here upon publication.

## Installation

```bash
git clone https://github.com/RyotaroOKabe/CrysTacit.git crystacit
cd crystacit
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

Paths in angle brackets are yours. The pretrained DiffCSP checkpoint is the frozen reference model. The values below are those of the manuscript. Set `PYTHONPATH=src` if you did not install the package, and run `--help` on any entry point for all arguments.

```bash
# 1. Fit the preference potential on the training folds (repeat for each fold)
python -m dpo.potential.train --pairs_pt <train_pairs.pt> --model_path <diffcsp_dir> --out_dir <potential> \
    --gamma 0.3 --epochs 100 --lr 1e-4 --wd 1e-4 --batch_size 32 --seed 42

# 2. Score each held-out fold with the potential that excluded it
python -m dpo.potential.score --pairs_pt <heldout_fold.pt> --potential_ckpt <potential>/potential_final.pt \
    --model_path <diffcsp_dir> --margins_out <margins_fold.pt>

# 3. Estimate the fraction of reversed labels from the pooled held-out margins
python -m dpo.filtering.run_flip_bayes --from_margins <fold0.pt>,<fold1.pt>,<fold2.pt>,<fold3.pt>,<fold4.pt> \
    --out_dir <eps> --beta0 1.0 --gamma 0.3

# 4. Record reference trajectories and fit the twisting network to the potential fitted on all labels
python -m dpo.doob.record_trajectories --model_path <diffcsp_dir> --out_dir <bank> --num_traj 16000 --k_timesteps 16 --seed 42
python -m dpo.doob.train_hnet --bank_dir <bank> --val_dir <bank_val> --potential_ckpt <potential>/potential_final.pt \
    --model_path <diffcsp_dir> --out_dir <hnet> --objective log --epochs 30 --lr 1e-4 --wd 1e-4 --seed 42

# 5. Generate with guidance. twisted32 is the twisted sampler with K = 32, and it is required
python -m dpo.doob.generate_guided --arms "base:NONE guided:<hnet>/hnet_final.pt:twisted32" --model_path <diffcsp_dir> \
    --out_root <out> --num_total 200 --batch_size 50 --step_lr 5e-6 --seed 2001
```

Steps 1 to 3 were run with this repository on a small input, and step 5 reproduced the structures of the manuscript exactly. Step 4 was checked only for its arguments here.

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

Scripts take their paths as arguments. External data default to `$CRYSTACIT_DATA` (default `data/`):

| Folder | Contents |
|---|---|
| `generated/` | generated structures and their potential values |
| `scores/` | band-structure scores of the generated structures |
| `phonon/nims/records/` | phonon database records |
| `blind_maps/`, `datasets/` | blinding maps and rating sets. Not public. The scripts that need them, `evaluate/blind_rater_*.py` and `reproduce/tie_mechanism.py`, show the analysis but do not run without them |

Result tables default to `results/`.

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

Trained weights, preference pairs and result tables will be released in a public repository upon publication. Crystal structures and labels from the Materials Project are used under CC BY 4.0. Synthesizability labels use the `theoretical` flag of the Materials Project, and no ICSD data are redistributed. Phonon data come from the sources cited in the manuscript.

## License and citation

MIT, see `LICENSE`. Third-party notices are in `NOTICE`. Please cite the manuscript, see `CITATION.cff`.
