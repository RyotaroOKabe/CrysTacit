#!/bin/bash
# Build the Python environment used for the manuscript.
#
#   bash install.sh <conda_prefix>          e.g. bash install.sh $HOME/envs/crystalpref
#
# What it does: conda env with Python 3.12.12 -> pip: torch 2.10.0 (CUDA 12.8 wheels)
# -> torch_scatter / torch_sparse prebuilt for torch 2.10.0+cu128 -> torch-geometric 2.7.0
# -> the rest, every version pinned to the environment the 12k batch was generated with.
# Needs network access. Takes about 15-25 min (the torch wheel alone is ~2.5 GB).
#
# The ONLY version-sensitive step is the PyG extension line: torch_scatter / torch_sparse
# must be compiled against exactly the torch + CUDA you installed (here 2.10.0 + cu128).
# If you change torch, change the -f URL to match (https://data.pyg.org/whl/).
set -euo pipefail
PREFIX=${1:?usage: bash install.sh <conda_prefix>}
export PYTHONNOUSERSITE=1          # never let ~/.local/lib/python3.12 shadow this env

conda create -y -p "$PREFIX" -c conda-forge python=3.12.12 pip
PY="$PREFIX/bin/python"

"$PY" -m pip install --upgrade "pip<26"
"$PY" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install torch_scatter==2.1.2 torch_sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.10.0+cu128.html
"$PY" -m pip install \
    torch-geometric==2.7.0 \
    pytorch-lightning==2.6.1 torchmetrics==1.8.2 \
    hydra-core==1.3.2 omegaconf==2.3.0 \
    pymatgen==2025.10.7 spglib==2.7.0 ase==3.27.0 monty==2025.3.3 \
    numpy==2.4.3 scipy==1.17.1 pandas==2.3.3 scikit-learn==1.8.0 networkx==3.6.1 sympy==1.14.0 \
    matplotlib==3.10.8 tqdm==4.67.3 PyYAML==6.0.3 python-dotenv==1.2.1 einops==0.8.2 \
    p_tqdm==1.4.2 pathos==0.3.5 pyxtal==1.1.2 SMACT==3.2.0 chgnet==0.4.2 wandb==0.25.0

# sanity: the versions the code was verified with
"$PY" - <<'EOF'
import torch, torch_scatter, torch_sparse, torch_geometric, pytorch_lightning, hydra, omegaconf, pymatgen.core, numpy
want = {"torch": "2.10.0+cu128", "torch_scatter": "2.1.2", "torch_sparse": "0.6.18",
        "torch_geometric": "2.7.0", "pytorch_lightning": "2.6.1", "hydra": "1.3.2",
        "omegaconf": "2.3.0", "pymatgen": "2025.10.7", "numpy": "2.4.3"}
got = {"torch": torch.__version__, "torch_scatter": torch_scatter.__version__,
       "torch_sparse": torch_sparse.__version__, "torch_geometric": torch_geometric.__version__,
       "pytorch_lightning": pytorch_lightning.__version__, "hydra": hydra.__version__,
       "omegaconf": omegaconf.__version__, "pymatgen": pymatgen.core.__version__,
       "numpy": numpy.__version__}
# the prebuilt PyG wheels carry a local tag ("2.1.2+pt210cu128"); compare the public version only
norm = lambda k, v: v if k == "torch" else v.split("+")[0]
bad = {k: (got[k], want[k]) for k in want if norm(k, got[k]) != norm(k, want[k])}
for k in want:
    print(f"  {k:20s} {got[k]}")
print("CUDA visible to torch:", torch.cuda.is_available(), "(False is normal on a login node)")
if bad:
    raise SystemExit(f"VERSION MISMATCH: {bad}")
print("install.sh: OK")
EOF
