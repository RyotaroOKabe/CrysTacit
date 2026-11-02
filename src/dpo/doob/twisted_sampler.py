"""A-4 v2: twisted per-step resampling -- eq. (19)'s ratio kernel, discretely.

    K_t^f(dm_{t-1} | m_t) = K_t^ref(dm_{t-1} | m_t) * h_{t-1}(m_{t-1}) / h_t(m_t)

Implementation: at every predictor step draw K candidate next-states from the
REFERENCE kernel (shared mean, K independent noise draws), evaluate
h_{t-1}(candidate) per candidate, and resample one candidate per structure
with self-normalized weights w_k ∝ h_{t-1} (the h_t denominator is constant
per structure and cancels). This is per-step twisted SMC with bias O(1/K),
exact as K -> infinity for exact h.

Why v2 replaced the guidance form (measured, 2026-08-16, progress doc §8):
guidance consumes GRADIENTS of the learned h exactly where its off-manifold
extrapolation error lives, and a spurious "bigger lattice = better" slope ran
volumes away to 1e8 A^3 (195/200 invalid). Here candidates never leave the
reference kernel's support -- runaway is structurally impossible -- and h is
only EVALUATED on-manifold, where it was trained.

Properties preserved from the v1 fork:
  * RNG call order: corrector identical to the reference sampler; predictor
    draws (rand_l, rand_t, rand_x) per candidate in the reference order, so
    K=1 is bit-identical to the reference sampler (with OR without hnet --
    evaluation consumes no RNG; tested).
  * t=1 draws no noise (all candidates coincide) => no twist at the last
    step, matching the reference exactly.
  * de novo only; K is a compute/accuracy parameter (like mc_samples), not a
    tempering knob -- frozen at K=8 for v2.
"""
import torch

from diffcsp.pl_modules.diffusion_w_type import MAX_ATOMIC_NUM


@torch.no_grad()
def sample_twisted(model, batch, hnet=None, step_lr: float = 5e-6,
                   n_candidates: int = 8,
                   collect_stats: bool = False) -> tuple[dict, dict]:
    """Reverse-sample one batch through the twisted (ratio) kernel.

    Args:
        model: frozen reference CSPDiffusion(WithType).
        batch: PyG de novo batch.
        hnet: trained HValueNet; None => plain reference process.
        step_lr: corrector step size (deployed 5e-6).
        n_candidates: K. K=1 or hnet=None reduces to the reference process.
        collect_stats: per-step effective sample size of the K weights
            (mean over structures), as "ess_k".

    Returns:
        (final, stats): final as in the other samplers; stats = {"ess_k":
        [per step]} when collected.
    """
    if getattr(model, "keep_coords", False) or getattr(model, "keep_lattice", False):
        raise ValueError("sample_twisted is de novo only")

    device = next(model.parameters()).device
    B = batch.num_graphs
    N = batch.num_nodes
    K = int(n_candidates)
    node2graph = batch.batch

    l_T = torch.randn([B, 3, 3]).to(device)
    x_T = torch.rand([N, 3]).to(device)
    t_T = torch.randn([N, MAX_ATOMIC_NUM]).to(device)

    T = model.beta_scheduler.timesteps
    x_t, l_t, t_t = x_T % 1.0, l_T, t_T
    stats: dict = {"ess_k": []} if collect_stats else {}

    for t in range(T, 0, -1):
        times = torch.full((B,), t, device=device)
        time_emb = model.time_embedding(times)

        alphas = model.beta_scheduler.alphas[t]
        alphas_cumprod = model.beta_scheduler.alphas_cumprod[t]
        sigmas = model.beta_scheduler.sigmas[t]
        sigma_x = model.sigma_scheduler.sigmas[t]
        sigma_norm = model.sigma_scheduler.sigmas_norm[t]
        c0 = 1.0 / torch.sqrt(alphas)
        c1 = (1 - alphas) / torch.sqrt(1 - alphas_cumprod)

        # ---- Corrector: identical to the reference sampler ----------------
        rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)
        rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
        rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

        step_size = step_lr * (sigma_x / model.sigma_scheduler.sigma_begin) ** 2
        std_x = torch.sqrt(2 * step_size)
        _, pred_x, _ = model.decoder(
            time_emb, t_t, x_t, l_t, batch.num_atoms, node2graph)
        pred_x = pred_x * torch.sqrt(sigma_norm)
        x_half = x_t - step_size * pred_x + std_x * rand_x

        # ---- Predictor: reference means, K candidate draws ----------------
        adjacent_sigma_x = model.sigma_scheduler.sigmas[t - 1]
        p_step = sigma_x ** 2 - adjacent_sigma_x ** 2
        p_std_x = torch.sqrt(
            (adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2))
            / (sigma_x ** 2))

        pred_l, pred_x, pred_t = model.decoder(
            time_emb, t_t, x_half, l_t, batch.num_atoms, node2graph)
        pred_x = pred_x * torch.sqrt(sigma_norm)
        mean_x = x_half - p_step * pred_x
        mean_l = c0 * (l_t - c1 * pred_l)
        mean_t = c0 * (t_t - c1 * pred_t)

        twist = hnet is not None and K > 1 and t > 1
        n_draw = K if twist else 1
        cand_x = torch.empty(n_draw, N, 3, device=device)
        cand_l = torch.empty(n_draw, B, 3, 3, device=device)
        cand_t = torch.empty(n_draw, N, MAX_ATOMIC_NUM, device=device)
        for k in range(n_draw):
            rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)
            rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            cand_x[k] = (mean_x + p_std_x * rand_x) % 1.0
            cand_l[k] = mean_l + sigmas * rand_l
            cand_t[k] = mean_t + sigmas * rand_t

        if twist:
            # h_{t-1} on all K*B candidate graphs in one forward
            tv = torch.full((n_draw * B,), t - 1, device=device, dtype=torch.long)
            na_rep = batch.num_atoms.repeat(n_draw)
            b_rep = torch.cat([node2graph + k * B for k in range(n_draw)])
            g = hnet(tv, cand_t.reshape(n_draw * N, MAX_ATOMIC_NUM),
                     cand_x.reshape(n_draw * N, 3),
                     cand_l.reshape(n_draw * B, 3, 3),
                     na_rep, b_rep).reshape(n_draw, B)
            w = torch.softmax(g, dim=0)                     # (K, B)
            k_star = torch.multinomial(w.T, 1).squeeze(1)   # (B,)
            if collect_stats:
                stats["ess_k"].append(
                    float((1.0 / (w ** 2).sum(dim=0)).mean() / n_draw))
        else:
            k_star = torch.zeros(B, dtype=torch.long, device=device)

        x_t = cand_x[k_star[node2graph], torch.arange(N, device=device)]
        l_t = cand_l[k_star, torch.arange(B, device=device)]
        t_t = cand_t[k_star[node2graph], torch.arange(N, device=device)]

    final = {
        "num_atoms": batch.num_atoms,
        "atom_types": t_t,
        "frac_coords": x_t,
        "lattices": l_t,
    }
    return final, stats
