"""Doob h-transform sampler for H-DDO (note §5, eqs. 18-20; Algorithm 1 line 10).

Additive module -- nothing under src/diffcsp/ or the existing src/dpo/ files is
modified.

  model.py               A-1  h_omega(M_t, t, c) value network (log-space)
  reference_sampler.py   A-2  trajectory-recording fork of CSPDiffusion.sample
  record_trajectories.py A-2  CLI: build the (M_t, t, X) training bank
"""
from dpo.doob.model import HValueNet, load_hnet, save_hnet  # noqa: F401
from dpo.doob.reference_sampler import sample_with_trajectory  # noqa: F401
