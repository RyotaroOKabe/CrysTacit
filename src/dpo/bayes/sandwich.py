"""Stage III: calibrate the GBI temperature eta by sandwich-variance matching.

    L_i(eps) = l_gamma(q_i(eps, b_hat)),  g_i = L_i'(eps_tilde),  h_i = L_i''(eps_tilde)
    A_hat = mean(h_i),  B_hat = var(g_i)   (cluster-robust variant available)
    eta_hat = A_hat / B_hat                (eq:eta-calibration)

Rationale: the generalized-posterior local variance (n*eta*A)^-1 is matched to
the M-estimator sandwich variance B/(n*A^2). Closed-form chain rule:
q_i = r_i + eps*d_i with d_i = 1 - 2*r_i, so g_i = d_i*l'(q_i), h_i = d_i^2*l''(q_i).

Fallback: if eps_tilde sits on the boundary or A_hat <= 0, the local quadratic
approximation is invalid; we bootstrap eps_tilde on the cached margins instead
and match the posterior variance to the bootstrap variance.
"""
import logging
import math
from dataclasses import dataclass

import torch

from dpo.losses.flip_aware_holder import dpd_loss_derivatives, flip_channel

logger = logging.getLogger(__name__)


@dataclass
class EtaResult:
    eta_hat: float
    A_hat: float
    B_hat: float
    used_bootstrap: bool
    n_cal: int


@dataclass
class EtaResult2D:
    """Matrix sandwich over (eps, b): calibrates eta for the beta-marginalized
    posterior (posterior.epsilon_posterior(marginalize_beta=True)).

    eta is chosen so the Laplace eps-MARGINAL variance of the 2-D generalized
    posterior matches the (eps, eps) entry of the matrix sandwich covariance:
        post cov  = (n * eta * A)^{-1}
        sandwich  = A^{-1} B A^{-1} / n
        => eta = (A^{-1})_{ee} / (A^{-1} B A^{-1})_{ee}
    Reduces to A/B in the 1-D case.
    """
    eta_hat: float
    A: torch.Tensor  # (2,2) mean Hessian in (eps, b)
    B: torch.Tensor  # (2,2) score covariance
    sd_eps: float    # sandwich sd of eps_tilde
    sd_b: float      # sandwich sd of b_hat (sets the b-marginalization grid)
    corr_eps_b: float
    n_cal: int
    # True when the local quadratic approximation was rejected and eta came
    # from the 1-D cached-margin bootstrap instead (see sandwich_2d).
    used_bootstrap: bool = False


def _g_h(margins: torch.Tensor, eps: float, b_hat: float, gamma: float,
         link=torch.sigmoid):
    # dq/deps = 1 - 2r for ANY link (q = eps + (1-2eps)r), so the 1-D
    # eps-sandwich below is link-agnostic; only r itself changes.
    r = link(torch.tensor(b_hat).exp() * margins)
    d = 1.0 - 2.0 * r
    q = flip_channel(r, eps)
    lp, lpp = dpd_loss_derivatives(q, gamma)
    return d * lp, d * d * lpp


def sandwich_2d(
    margins: torch.Tensor, eps: float, b_hat: float, gamma: float,
    cluster_ids: list | None = None, boundary_tol: float = 1e-4,
) -> EtaResult2D:
    """Matrix sandwich in (eps, b) with analytic derivatives. LOGIT-ONLY:
    L_eb / L_bb below use the logistic identity dr/db = r(1-r)*beta*m; for
    non-logit links use the 1-D eta_sandwich (link-agnostic in eps).

    With beta = e^b, r = sigmoid(beta*m), d = 1-2r, q = r + eps*d,
    u := dq/db = (1-2*eps)*r*(1-r)*beta*m:

        g = [ d*l'(q),  u*l'(q) ]
        L_ee = d^2*l''
        L_eb = -2*r*(1-r)*beta*m*l' + d*u*l''
        L_bb = u^2*l'' + l'*(1-2*eps)*m*r*(1-r)*beta*(beta*m*(1-2r) + 1)

    Verified against torch.autograd in tests/test_flip_aware_holder.py.
    """
    m = margins.detach().double().flatten()
    n = m.numel()
    beta = math.exp(float(b_hat))
    r = torch.sigmoid(beta * m)
    d = 1.0 - 2.0 * r
    q = (r + eps * d).clamp(1e-7, 1 - 1e-7)
    lp, lpp = dpd_loss_derivatives(q, gamma)
    rp = r * (1.0 - r)                       # sigmoid'
    u = (1.0 - 2.0 * eps) * rp * beta * m    # dq/db

    g = torch.stack([d * lp, u * lp], dim=1)              # (n, 2)
    L_ee = d * d * lpp
    L_eb = -2.0 * rp * beta * m * lp + d * u * lpp
    L_bb = u * u * lpp + lp * (1.0 - 2.0 * eps) * m * rp * beta * (
        beta * m * (1.0 - 2.0 * r) + 1.0
    )
    A = torch.stack(
        [
            torch.stack([L_ee.mean(), L_eb.mean()]),
            torch.stack([L_eb.mean(), L_bb.mean()]),
        ]
    )
    gc = g - g.mean(dim=0, keepdim=True)                # (n, 2) centered scores
    if cluster_ids is not None:
        # cluster-robust B: sum centered scores within each cluster, then
        # covariance over cluster-sums (note §8 caution: annotator/material
        # /shared-crystal clustering -> iid B under-estimates variance).
        if len(cluster_ids) != n:
            raise ValueError("cluster_ids length must match margins")
        sums: dict = {}
        for i, cid in enumerate(cluster_ids):
            sums[cid] = sums.get(cid, torch.zeros(2, dtype=torch.float64)) + gc[i]
        C = torch.stack(list(sums.values()))           # (n_clusters, 2)
        B = C.T @ C / n
    else:
        B = gc.T @ gc / n

    Ainv = torch.linalg.inv(A)
    S = Ainv @ B @ Ainv                       # * (1/n) for the actual cov
    eta = (Ainv[0, 0] / S[0, 0]).item()
    sd_eps = (S[0, 0] / n).sqrt().item()
    sd_b = (S[1, 1] / n).sqrt().item()
    corr = (S[0, 1] / (S[0, 0].sqrt() * S[1, 1].sqrt())).item()

    # --- validity guard (note L254: "if eps_tilde lies on a boundary or
    # A_hat <= 0, use a cached-margin bootstrap instead of the local sandwich")
    #
    # S[0,0] >= 0 whenever B is PSD, so eta <= 0 means (A^{-1})_ee <= 0: the
    # Hessian is not positive definite at the reported optimum and the local
    # quadratic approximation does not describe the posterior. The 1-D path has
    # enforced this since it was written; the 2-D path did not, and the
    # marginalized posterior consumes the 2-D value -- so a non-PD cell produced
    # a negative temperature, which flips the sign of the exponent and collapses
    # the posterior onto eps = 0. Observed in 8 near-tie cells on 2026-08-13,
    # every one of them at sign agreement 0.51-0.59 (i.e. no information about
    # eps at all), which is exactly the regime the note anticipates.
    on_boundary = eps < boundary_tol or eps > 0.5 - boundary_tol
    A_pd = bool(torch.linalg.eigvalsh(A).min().item() > 0)
    ok = (not on_boundary) and A_pd and math.isfinite(eta) and eta > 0
    if ok:
        return EtaResult2D(
            eta_hat=eta, A=A, B=B, sd_eps=sd_eps, sd_b=sd_b,
            corr_eps_b=corr, n_cal=n, used_bootstrap=False,
        )

    logger.warning(
        "sandwich_2d: local approximation rejected (eps=%.4g, A_pd=%s, "
        "eta=%.4g); falling back to the 1-D cached-margin bootstrap",
        eps, A_pd, eta,
    )
    eta = eta_sandwich(m, eps, b_hat, gamma, cluster_ids=cluster_ids,
                       boundary_tol=boundary_tol).eta_hat
    # sd_b widens the b-marginalization grid; a non-finite value would silently
    # empty it, so fall back to a deliberately wide unit sd rather than nan.
    if not math.isfinite(sd_b) or sd_b <= 0:
        sd_b = 1.0
    if not math.isfinite(sd_eps) or sd_eps <= 0:
        sd_eps = float("nan")
    if not math.isfinite(corr):
        corr = float("nan")
    return EtaResult2D(
        eta_hat=eta, A=A, B=B, sd_eps=sd_eps, sd_b=sd_b,
        corr_eps_b=corr, n_cal=n, used_bootstrap=True,
    )


def eta_sandwich(
    margins: torch.Tensor,
    eps_tilde: float,
    b_hat: float,
    gamma: float,
    cluster_ids: list | None = None,
    boundary_tol: float = 1e-4,
    n_boot: int = 500,
    seed: int = 42,
    link=None,
) -> EtaResult:
    """Compute eta_hat = A_hat / B_hat with optional cluster-robust B_hat.

    `link` (optional, dpo.bayes.links): CDF for r = link(beta*m); None =
    sigmoid. The eps-derivative structure is link-independent.

    Args:
        margins: Cached calibration margins m_i (1-D tensor).
        eps_tilde, b_hat: Stage II MAP point.
        gamma: Robustness parameter.
        cluster_ids: Optional list (len n) of hashable cluster keys (e.g.
            material_id). B_hat becomes the cluster-robust score variance
            (1/n) * sum_c (sum_{i in c} (g_i - g_bar))^2.
        boundary_tol: eps_tilde below this (or above 1/2 - tol) triggers the
            bootstrap fallback.
        n_boot: Bootstrap resamples for the fallback.
        seed: Bootstrap seed.

    Returns:
        EtaResult. eta_hat is always finite and > 0 (guarded).
    """
    link = link or torch.sigmoid
    margins = margins.detach().double().flatten()
    n = margins.numel()

    g, h = _g_h(margins, eps_tilde, b_hat, gamma, link)
    A = h.mean().item()
    g_bar = g.mean()

    if cluster_ids is not None:
        if len(cluster_ids) != n:
            raise ValueError("cluster_ids length must match margins")
        sums: dict = {}
        for gi, cid in zip((g - g_bar).tolist(), cluster_ids):
            sums[cid] = sums.get(cid, 0.0) + gi
        B = sum(s * s for s in sums.values()) / n
    else:
        B = ((g - g_bar) ** 2).mean().item()

    on_boundary = eps_tilde < boundary_tol or eps_tilde > 0.5 - boundary_tol
    if not on_boundary and A > 0 and B > 0:
        return EtaResult(eta_hat=A / B, A_hat=A, B_hat=B, used_bootstrap=False, n_cal=n)

    # --- bootstrap fallback ---------------------------------------------
    # Local sandwich invalid; estimate var(eps_tilde) by resampling margins
    # and re-solving a cheap 1-D eps-MAP at fixed b_hat, then match
    # (n * eta * A_+)^{-1} = var_boot.
    logger.warning(
        "eta_sandwich: boundary/curvature fallback (eps_tilde=%.4g, A=%.4g)",
        eps_tilde, A,
    )
    from dpo.bayes.calibrate import _objective  # reuse; fixed-b 1-D solve below

    gen = torch.Generator().manual_seed(seed)
    ests = []
    grid = torch.linspace(1e-4, 0.5 - 1e-4, 501, dtype=torch.float64)
    for _ in range(n_boot):
        idx = torch.randint(0, n, (n,), generator=gen)
        m_b = margins[idx]
        r = link(torch.tensor(b_hat).exp() * m_b)
        # 1-D grid solve of the data term only (priors negligible for var est.)
        q = grid[:, None] + (1.0 - 2.0 * grid[:, None]) * r[None, :]
        from dpo.losses.flip_aware_holder import normalized_dpd_loss
        obj = normalized_dpd_loss(q, gamma).mean(dim=1)
        ests.append(grid[obj.argmin()].item())
    var_boot = torch.tensor(ests).var().item()
    A_plus = max(A, 1e-8)
    eta = 1.0 / max(n * A_plus * var_boot, 1e-12)
    return EtaResult(eta_hat=eta, A_hat=A, B_hat=B, used_bootstrap=True, n_cal=n)
