"""A-4: Doob-guided reverse sampling (note eq. 19 in guidance form).

v1 implements the continuous-time equivalence the note states in 6.4: adding
grad log h to the score. Discrete-time this is an APPROXIMATION of the exact
ratio kernel K_ref * h_{t-1}/h_t (the telescoping
exactness argument of note 6.3 applies to the ratio kernel).

Channel-specific injection (sign conventions
resolved analytically and covered by tests):

  coords   PC sampling; ``pred_x * sqrt(sigma_norm)`` is the NEGATIVE score
           (d_log_p_wrapped_normal returns -grad log p), so guidance
           SUBTRACTS grad_x g from it -- in both corrector and predictor.
  lattice  ancestral DDPM in eps-prediction form: eps_tilde =
           eps_hat - sqrt(1 - alpha_cumprod_t) * grad_l g.
  types    same, in the continuous (N, 100) type space.

Guidance scale is FIXED at 1 (anti-tuning; a knob would deviate from Q_f).
The h-net gradient is computed under a local enable_grad inside the
otherwise no-grad loop; the guidance adds NO RNG calls, so with hnet=None
the loop is RNG-parity-identical to the reference sampler (tested bitwise).

RNG parity with ``CSPDiffusion.sample`` / ``sample_with_trajectory`` is
preserved exactly (all draws kept, in order, including unused ones).
"""
import torch

from diffcsp.pl_modules.diffusion_w_type import MAX_ATOMIC_NUM


def _grads(hnet, t_scalar, t_t, x_t, l_t, num_atoms, node2graph, device):
    """(grad_x g, grad_l g, grad_type g) at the given state; no RNG."""
    with torch.enable_grad():
        x = x_t.detach().requires_grad_(True)
        latt = l_t.detach().requires_grad_(True)
        ty = t_t.detach().requires_grad_(True)
        tv = torch.full((num_atoms.numel(),), t_scalar, device=device,
                        dtype=torch.long)
        g = hnet(tv, ty, x, latt, num_atoms, node2graph)
        gx, gl, gt = torch.autograd.grad(g.sum(), (x, latt, ty),
                                         allow_unused=True)
    gx = torch.zeros_like(x_t) if gx is None else gx.detach()
    gl = torch.zeros_like(l_t) if gl is None else gl.detach()
    gt = torch.zeros_like(t_t) if gt is None else gt.detach()
    return gx, gl, gt


@torch.no_grad()
def sample_guided(model, batch, hnet=None, step_lr: float = 5e-6,
                  collect_stats: bool = False,
                  channels: str = "xlt") -> tuple[dict, dict]:
    """Reverse-sample one batch with (optional) Doob h-guidance.

    Args:
        model: frozen reference CSPDiffusion(WithType).
        batch: PyG de novo batch (num_atoms / num_nodes).
        hnet: trained HValueNet, or None for the plain reference process
            (bit-identical to the unguided sampler -- the degeneration test).
        step_lr: corrector step size (deployed P_ref value 5e-6).
        collect_stats: record per-step mean |grad g| per channel.
        channels: which channels receive guidance -- subset of "xlt"
            (x=coords, l=lattice, t=types). Diagnostic knob for localizing
            failure modes; production runs use the full "xlt".

    Returns:
        (final, stats): final = {"num_atoms", "atom_types" (N,100),
        "frac_coords", "lattices"}; stats = {"grad_x", "grad_l", "grad_t":
        list per step} when collect_stats else {}.
    """
    if getattr(model, "keep_coords", False) or getattr(model, "keep_lattice", False):
        raise ValueError("sample_guided is de novo only")

    device = next(model.parameters()).device
    batch_size = batch.num_graphs

    l_T = torch.randn([batch_size, 3, 3]).to(device)
    x_T = torch.rand([batch.num_nodes, 3]).to(device)
    t_T = torch.randn([batch.num_nodes, MAX_ATOMIC_NUM]).to(device)

    T = model.beta_scheduler.timesteps
    x_t, l_t, t_t = x_T % 1.0, l_T, t_T
    stats: dict = {"grad_x": [], "grad_l": [], "grad_t": []} if collect_stats else {}

    for t in range(T, 0, -1):
        times = torch.full((batch_size,), t, device=device)
        time_emb = model.time_embedding(times)

        alphas = model.beta_scheduler.alphas[t]
        alphas_cumprod = model.beta_scheduler.alphas_cumprod[t]
        sigmas = model.beta_scheduler.sigmas[t]
        sigma_x = model.sigma_scheduler.sigmas[t]
        sigma_norm = model.sigma_scheduler.sigmas_norm[t]
        c0 = 1.0 / torch.sqrt(alphas)
        c1 = (1 - alphas) / torch.sqrt(1 - alphas_cumprod)
        eps_coef = torch.sqrt(1.0 - alphas_cumprod)   # eps-space guidance coef

        # ---- Corrector (draw order matches the reference sampler) --------
        rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)
        rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
        rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

        step_size = step_lr * (sigma_x / model.sigma_scheduler.sigma_begin) ** 2
        std_x = torch.sqrt(2 * step_size)

        _, pred_x, _ = model.decoder(
            time_emb, t_t, x_t, l_t, batch.num_atoms, batch.batch)
        pred_x = pred_x * torch.sqrt(sigma_norm)
        if hnet is not None and "x" in channels:
            gx, _, _ = _grads(hnet, t, t_t, x_t, l_t,
                              batch.num_atoms, batch.batch, device)
            pred_x = pred_x - gx           # negative-score convention
        x_t_minus_05 = x_t - step_size * pred_x + std_x * rand_x
        l_t_minus_05 = l_t
        t_t_minus_05 = t_t

        # ---- Predictor ---------------------------------------------------
        rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)
        rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
        rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

        adjacent_sigma_x = model.sigma_scheduler.sigmas[t - 1]
        step_size = sigma_x ** 2 - adjacent_sigma_x ** 2
        std_x = torch.sqrt(
            (adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2))
            / (sigma_x ** 2))

        pred_l, pred_x, pred_t = model.decoder(
            time_emb, t_t_minus_05, x_t_minus_05, l_t_minus_05,
            batch.num_atoms, batch.batch)
        pred_x = pred_x * torch.sqrt(sigma_norm)
        if hnet is not None:
            gx, gl, gt = _grads(hnet, t, t_t_minus_05, x_t_minus_05,
                                l_t_minus_05, batch.num_atoms, batch.batch,
                                device)
            if "x" in channels:
                pred_x = pred_x - gx                 # negative score
            if "l" in channels:
                pred_l = pred_l - eps_coef * gl      # eps-prediction form
            if "t" in channels:
                pred_t = pred_t - eps_coef * gt
            if collect_stats:
                stats["grad_x"].append(float(gx.abs().mean()))
                stats["grad_l"].append(float(gl.abs().mean()))
                stats["grad_t"].append(float(gt.abs().mean()))

        x_t = (x_t_minus_05 - step_size * pred_x + std_x * rand_x) % 1.0
        l_t = c0 * (l_t_minus_05 - c1 * pred_l) + sigmas * rand_l
        t_t = c0 * (t_t_minus_05 - c1 * pred_t) + sigmas * rand_t

    final = {
        "num_atoms": batch.num_atoms,
        "atom_types": t_t,
        "frac_coords": x_t,
        "lattices": l_t,
    }
    return final, stats
