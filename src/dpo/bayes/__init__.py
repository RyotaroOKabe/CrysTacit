"""Stage II-IV of the flip-aware Hölder-Bayes procedure.

All functions here operate on CACHED scalar margins (no diffusion forward):
  calibrate.calibrate_beta_eps   — Stage II: held-out MAP for (eps_tilde, beta_hat)
  sandwich.eta_sandwich          — Stage III: GBI temperature eta_hat = A_hat/B_hat
  posterior.epsilon_posterior    — Stage IV: 1-D quadrature posterior for eps
  posterior.pair_flip_probabilities — pair-level tau_i integrated over the posterior

"""
from dpo.bayes.calibrate import calibrate_beta_eps
from dpo.bayes.sandwich import eta_sandwich, sandwich_2d
from dpo.bayes.posterior import (
    epsilon_posterior,
    epsilon_posterior_marginal,
    pair_flip_probabilities,
)

__all__ = [
    "calibrate_beta_eps",
    "eta_sandwich",
    "sandwich_2d",
    "epsilon_posterior",
    "epsilon_posterior_marginal",
    "pair_flip_probabilities",
]
