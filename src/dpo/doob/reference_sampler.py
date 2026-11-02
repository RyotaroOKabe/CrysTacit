"""Trajectory-recording fork of ``CSPDiffusion.sample`` (A-2).

Runs the reference reverse process exactly as ``diffusion_w_type.py:151`` does
-- every ``torch.randn``/``torch.rand`` call is kept, in order, INCLUDING the
draws the original makes but never uses -- so under the same seed and
determinism flags the final structures are bit-identical to the unforked
sampler (asserted in tests/test_doob.py::test_fork_matches_original_sampler).

Differences from the original (2026-08-15 review finding R3):

  * keeps only the CURRENT state instead of the full trajectory dict
    (the original materializes all T+1 states on device);
  * records the requested timesteps ``record_ts`` -- with the continuous
    (N, 100) atom-type vectors the original argmaxes away -- moved to CPU
    as they are produced;
  * does not build ``traj_stack``;
  * de novo only: ``keep_coords`` / ``keep_lattice`` models are rejected.

The recorded (M_t, t) states plus the final M_0 = X are the training data for
h_omega (note eq. 20): no labels are needed, and e^{-f(X)} is computed at
TRAINING time, not here.
"""
import torch

from diffcsp.pl_modules.diffusion_w_type import MAX_ATOMIC_NUM


@torch.no_grad()
def sample_with_trajectory(model, batch, step_lr: float = 5e-6,
                           record_ts=()) -> tuple[dict, list[dict]]:
    """Reverse-sample one batch, recording states at ``record_ts``.

    Args:
        model: A loaded CSPDiffusion(WithType) module (frozen P_ref).
        batch: PyG batch with num_atoms/num_nodes (de novo conditions).
        step_lr: Corrector step size; 5e-6 = the deployed P_ref value
            (gen_paired_unconstrained.py default).
        record_ts: Iterable of int timesteps t in [1, T] to record. The state
            at t is recorded exactly once; T = pure noise, 0 = the final X
            (always returned, never needs to be in record_ts).

    Returns:
        (final, records):
          final: {"num_atoms", "atom_types" (N,100 continuous),
                  "frac_coords" (N,3 in [0,1)), "lattices" (B,3,3)} -- the
                  same content as the original sampler's ``traj[0]``.
          records: list of {"t", "frac_coords", "lattices", "atom_types"}
                  (CPU tensors), ascending in recording order T -> 1.
    """
    if getattr(model, "keep_coords", False) or getattr(model, "keep_lattice", False):
        raise ValueError("sample_with_trajectory is de novo only "
                         "(keep_coords/keep_lattice unsupported)")

    device = next(model.parameters()).device
    record_ts = {int(t) for t in record_ts}
    batch_size = batch.num_graphs

    l_T = torch.randn([batch_size, 3, 3]).to(device)
    x_T = torch.rand([batch.num_nodes, 3]).to(device)
    t_T = torch.randn([batch.num_nodes, MAX_ATOMIC_NUM]).to(device)

    T = model.beta_scheduler.timesteps
    x_t, l_t, t_t = x_T % 1.0, l_T, t_T
    records: list[dict] = []

    def _maybe_record(t: int, x, latt, ty) -> None:
        if t in record_ts:
            records.append({
                "t": int(t),
                "frac_coords": x.detach().cpu().clone(),
                "lattices": latt.detach().cpu().clone(),
                "atom_types": ty.detach().cpu().clone(),
            })

    _maybe_record(T, x_t, l_t, t_t)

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

        # -- Corrector. The original draws rand_l/rand_t here without using
        #    them; the draws are kept for RNG-stream parity.
        rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)
        rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
        rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

        step_size = step_lr * (sigma_x / model.sigma_scheduler.sigma_begin) ** 2
        std_x = torch.sqrt(2 * step_size)

        _, pred_x, _ = model.decoder(
            time_emb, t_t, x_t, l_t, batch.num_atoms, batch.batch)
        pred_x = pred_x * torch.sqrt(sigma_norm)
        x_t_minus_05 = x_t - step_size * pred_x + std_x * rand_x
        l_t_minus_05 = l_t
        t_t_minus_05 = t_t

        # -- Predictor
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

        x_t = (x_t_minus_05 - step_size * pred_x + std_x * rand_x) % 1.0
        l_t = c0 * (l_t_minus_05 - c1 * pred_l) + sigmas * rand_l
        t_t = c0 * (t_t_minus_05 - c1 * pred_t) + sigmas * rand_t

        _maybe_record(t - 1, x_t, l_t, t_t)

    final = {
        "num_atoms": batch.num_atoms,
        "atom_types": t_t,
        "frac_coords": x_t,
        "lattices": l_t,
    }
    return final, records
