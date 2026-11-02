"""H-DDO potential-based filter.

Exact terminal-distribution margins for the flip-aware Hölder-Bayes filter:
the aligned law is an exponential tilt Q_f ∝ exp(-f) P_ref of the frozen
reference DiffCSP, so the DPO logit is the potential difference
d_i = f(x^loser) - f(x^winner) — no diffusion likelihood, no denoising
surrogate, no MC over timesteps.

This package is ADDITIVE (parallel-runner convention, same as
filtering/run_flip_bayes.py): nothing in dpo/losses, dpo/bayes,
dpo/filtering, dpo/training or dpo/models is modified. Stages II-IV run
through the UNMODIFIED ``dpo.filtering.run_flip_bayes --from_margins`` on
margin caches written by ``dpo.potential.score``.

"""
