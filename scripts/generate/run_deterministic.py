#!/usr/bin/env python
"""Run the paired-generation harness with CUDA determinism forced on.

Why this exists
---------------
Measured on 2026-08-04: generating from the same checkpoint, with the same seed,
twice inside a single job produces different structures -- 1 of 60 CIFs matched
by md5. Reruns are therefore not comparable, which is what stopped the new G0
from matching the a0 generated in July (2 of 199 matched). With several more
conditions to try before 08-14, that is worth fixing.

The non-determinism is reachable in principle: torch_scatter.scatter_sum ends in
`out.scatter_add_(dim, index, src)`, a native PyTorch op, and scatter_add_ on
CUDA is one of the operations `use_deterministic_algorithms` governs. It is not a
third-party kernel outside PyTorch's view.

This is a wrapper, not an edit, because `src/` is frozen at tag
src-frozen-2026-08-04 and the scatter calls live in src/diffcsp/. Setting the
flags here and then importing the harness reaches the same code without touching
it.

⚠️ Determinism cannot recover the July a0. That run was non-deterministic, so no
setting reproduces its particular realisation. What this buys is reproducibility
from here on.

How to run (env: mat_gen_all; CUBLAS_WORKSPACE_CONFIG must be set by the caller,
PyTorch reads it at CUDA init)
------------------------------------------------------------------------------
  CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONNOUSERSITE=1 PYTHONPATH=src python \
      scripts/run_gen_deterministic.py \
      --models "A:NONE B:NONE" --num_total 60 --seed 42 \
      --out_root results/2026-08-04_determinism_test_v2
"""
import os
import sys

import torch

# --- forced before the harness (and thus the model) is imported --------------
# warn_only lets an op with no deterministic implementation fall back with a
# warning instead of killing the run: a partial fix is still informative, and a
# hard failure here would tell us nothing about which op is responsible.
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
if _cfg not in (":4096:8", ":16:8"):
    print(f"WARNING: CUBLAS_WORKSPACE_CONFIG={_cfg!r}; cuBLAS GEMMs may stay "
          f"non-deterministic. Set it to ':4096:8' in the environment before "
          f"python starts -- PyTorch reads it at CUDA initialisation.",
          file=sys.stderr)

print(f"[determinism] use_deterministic_algorithms=True (warn_only)  "
      f"cudnn.deterministic={torch.backends.cudnn.deterministic}  "
      f"cudnn.benchmark={torch.backends.cudnn.benchmark}  "
      f"CUBLAS_WORKSPACE_CONFIG={_cfg!r}")

# The harness parses sys.argv itself, so hand the remaining arguments straight
# through and let its main() run.
sys.path.insert(0, os.path.dirname(__file__))
import runpy

_HARNESS = os.path.join(os.path.dirname(__file__), "generate_base.py")
runpy.run_path(_HARNESS, run_name="__main__")
