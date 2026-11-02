"""Optional link functions for the clean-probability map r = link(beta * m).

Motivation (2026-07-25 local analysis, results/2026-07-23_outage_local/
link_misspec): in the unsaturated regime (flatness-like margins, which is
also where the human A/B data lives) the default logistic link's tail shape
is misspecified and the flip channel absorbs the mismatch as phantom flips
(flip00 eps_hat 0.066 under logit vs 0.008 under cauchit, with cauchit also
fitting better). Heavier-tailed links natively allow "confidently wrong"
clean pairs. In saturated regimes (energy/magmom) the link choice is
immaterial — all CDFs agree once |beta*m| is large.

All links are exact closed forms (no special-function dependencies), map
R -> (0, 1), are monotone, and satisfy F(0) = 1/2:

    logit   sigma(x)
    probit  Phi(x) = (1 + erf(x / sqrt(2))) / 2
    t2      Student-t nu=2:  1/2 + x / (2 * sqrt(2 + x^2))
    t4      Student-t nu=4:  1/2 + (3/8) u (1 - u^2/12),  u = x / sqrt(1 + x^2/4)
            (u -> +/-2 as x -> +/-inf, giving F -> 1/0; F'(0) = 3/8 = t4 pdf(0))
    cauchit Cauchy: 1/2 + arctan(x) / pi

Use: pass `link=get_link("cauchit")` (or any callable tensor -> tensor) to
calibrate_beta_eps / eta_sandwich / epsilon_posterior /
pair_flip_probabilities. Default (None) is torch.sigmoid — byte-identical
to the historical behavior. sandwich_2d is logit-only (its analytic L_eb /
L_bb use the logistic derivative identity r' = r(1-r)); use the 1-D
eta_sandwich for non-logit links.
"""
import math

import torch

_SQRT2 = math.sqrt(2.0)


def _probit(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / _SQRT2))


def _t2(x: torch.Tensor) -> torch.Tensor:
    return 0.5 + x / (2.0 * torch.sqrt(2.0 + x * x))


def _t4(x: torch.Tensor) -> torch.Tensor:
    u = x / torch.sqrt(1.0 + x * x / 4.0)
    return 0.5 + (3.0 / 8.0) * u * (1.0 - u * u / 12.0)


def _cauchit(x: torch.Tensor) -> torch.Tensor:
    return 0.5 + torch.atan(x) / math.pi


LINKS = {
    "logit": torch.sigmoid,
    "probit": _probit,
    "t2": _t2,
    "t4": _t4,
    "cauchit": _cauchit,
}


def get_link(name: str):
    """Resolve a link name to its CDF callable. KeyError lists valid names."""
    try:
        return LINKS[name]
    except KeyError:
        raise KeyError(
            f"unknown link '{name}'; valid: {sorted(LINKS)}"
        ) from None
