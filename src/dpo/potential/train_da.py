"""DDO Phase I: Dual Averaging (Kawata et al. 2025, Alg. 4.1 / D.1) for the potential f.

Source : Kawata et al., "Direct Distributional Optimization for Provable Alignment
         of Diffusion Models" (arXiv 2502.02954): eq. (2) DPO functional derivative,
         eq. (47) recurrence, Algorithm D.1 (Option 1, beta = beta').

This module is ADDITIVE. It does not modify dpo.potential.train / model / score,
and it writes checkpoints with the same ``save_potential`` schema, so a DA
potential is a drop-in replacement for the direct-SGD potential in every
downstream consumer (dpo.potential.score, the Doob h-net, B-T7).

THE ALGORITHM (Option 1, beta = beta', one model kept)
------------------------------------------------------
q^(k) ∝ exp(-f_k) p_ref.  For k = 1 .. n_da_iters:

    g_k(x)      = δF/δq(q^(k), x)                     eq. (2), on the bank
    target_k(x) = k/(k+2) f_k(x) + 2/(beta (k+2)) clip(g_k(x), ±clip)
    f_{k+1}     <- MSE regression of the network onto target_k (warm start from f_k)

⚠️ Iteration count: Algorithm 4.1's K loops k = 1..K-1, so its K=1 means NO
regression. Figure 3's "iter=k" counts regressions. ``--n_da_iters`` counts
REGRESSIONS (= Figure 3's iter = Algorithm K - 1). "K = 1, 2, 3" means
n_da_iters = 1, 2, 3.

THE DPO FUNCTIONAL DERIVATIVE, eq. (2), in log space
----------------------------------------------------
With q = e^{-f} p_ref / Z_f,  Inv(f, x) = Z_f / e^{-f(x)} = exp(f(x) + log Z_f):

    δL/δq(x) = Inv(f,x) * tau * ( - E_{x_l}[ σ(tau (f(x) - f(x_l)))  1{x > x_l} ]
                                  + E_{x_w}[ σ(tau (f(x_w) - f(x)))  1{x_w > x} ] )

(1 - σ(-a) = σ(a) was used).  ``tau`` is the paper's γ, the DPO temperature —
named ``--dpo_temp`` here because this repo's γ = 0.3 is the Hölder exponent
(NOT used by this module).  log Z_f = logsumexp(-f_bank) - log n is the same
quantity ``dpo.potential.train._kl_snis`` computes. Inv is invariant to f -> f+c.
Kawata clip δF/δq at ±20 (their Appendix D.2); ``--clip`` defaults to 20 and
the clip fraction is logged every iteration.

DEVIATIONS from the paper, all recorded in the config
---------------------------------------------
1. p_ref is the empirical measure of the training-fold materials (the bank), not
   DiffCSP samples: the phonon preference is only computable on the corpus.
2. The inner expectations run over the SAME-N stratum of x. With the objective
   defined as the pi_s-weighted mixture of per-stratum DPO losses, eq. (2) keeps
   its form and pi_s cancels; this matches how the pairs were built.
3. Ties (|Δscore|/sd < tie_frac) carry no preference, as in build_phonon_pairs.py.
4. Preference on the bank is a FUNCTION of the descriptor (higher = winner for
   omega_ac_max), not a human label — human-label DA is out of scope.

THE CONTROL ARM (``--optimizer sgd``)
-------------------------------------
Same bank, same objective  L(q) = L_DPO(tau) + beta * KL(q || p_ref),  same
network, same seed; the ONLY change is the optimizer: direct AdamW on the
empirical objective.  Batches are stratum-grouped (all in-batch ordered pairs
of one N-stratum) so the DPO term estimates the same pi_s-weighted mixture;
the KL term is the in-batch SNIS estimate (biased for small batches — recorded).
Total bank-epochs are matched: sgd_epochs = n_da_iters * epochs_per_iter, and a
checkpoint is written every epochs_per_iter epochs to pair with DA iterations.

Usage:
    PYTHONNOUSERSITE=1 PYTHONPATH=src python -m dpo.potential.train_da \
        --bank_pt results/2026-09-02_ddo_phase1/bank_omega_ac_max_ex0.pt \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --out_dir checkpoints/ddo_phase1/omega_ac_max_ex0/da_b0.04_s42 \
        --optimizer da --beta_reg 0.04 --dpo_temp 1.0 --n_da_iters 3 \
        --epochs_per_iter 100 --seed 42
"""
import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

from dpo.potential.model import CrystalPotential, save_potential
from dpo.preference.dataset import PreferencePairDataset


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- bank
class Bank:
    """Bank materials as PyG Data + score / stratum tensors + preference matrices.

    Two preference modes (``bank["pref_mode"]``):
      dense  (default; phonon Phase I): P[i, j] is a FUNCTION of the descriptor within
             each same-N stratum (build_bank.py).  Unchanged.
      sparse:
             the preference is exactly the LABELED PAIRS in ``bank["pairs"]`` (winner,
             loser index rows), with p_ref = the empirical measure of the bank.  Used
             for the MLIP / function-flatness epsilon lines (the injected flips live in
             the pair labels, so a descriptor-function P would erase them) and for the
             human labels (obstacle B: no preference exists off the labeled support).
    """

    def __init__(self, bank_pt: str, device: str):
        b = torch.load(bank_pt, weights_only=False)
        mats = b["materials"]
        self.n = len(mats)
        self.datas = [PreferencePairDataset._crystal_to_data(m["crystal"]) for m in mats]
        self.meta = {k: v for k, v in b.items() if k not in ("materials", "pairs")}
        self.device = device
        self.sparse = b.get("pref_mode", "dense") == "sparse"
        self.strata = {}
        if self.sparse:
            # labeled pairs (winner_idx, loser_idx); duplicates allowed (count as weight)
            self.pairs = torch.as_tensor(b["pairs"], dtype=torch.long).cpu()
            assert self.pairs.ndim == 2 and self.pairs.shape[1] == 2
            self.m = int(self.pairs.shape[0])
            self.score = None
            self.stratum = torch.tensor([m.get("stratum", 0) for m in mats], dtype=torch.long)
            return
        self.score = torch.tensor([m["score"] for m in mats], dtype=torch.float64)
        self.stratum = torch.tensor([m["stratum"] for m in mats], dtype=torch.long)
        self.sd = float(b["score_sd"])
        self.tie_frac = float(b["tie_frac"])
        self.higher_is_winner = bool(b.get("higher_is_winner", True))
        # per-stratum index lists and preference matrices P[i, j] = 1 iff i > j
        for s in sorted(set(self.stratum.tolist())):
            idx = torch.nonzero(self.stratum == s).flatten()
            self.strata[int(s)] = (idx, self.pref_matrix(idx).to(device))

    def pref_matrix(self, idx: torch.Tensor) -> torch.Tensor:
        """P[i, j] = 1 iff bank[idx[i]] is preferred to bank[idx[j]] (float64)."""
        s = self.score[idx]
        diff = s[:, None] - s[None, :]
        if not self.higher_is_winner:
            diff = -diff
        return ((diff > 0) & (diff.abs() / self.sd >= self.tie_frac)).to(torch.float64)

    def batches(self, order, batch_size: int):
        for i in range(0, len(order), batch_size):
            sel = order[i:i + batch_size]
            yield sel, Batch.from_data_list([self.datas[j] for j in sel]).to(self.device)


@torch.no_grad()
def eval_bank(model, bank: Bank, batch_size: int = 128) -> torch.Tensor:
    """f on every bank material, float64, shape (n,)."""
    model.eval()
    out = torch.empty(bank.n, dtype=torch.float64)
    for sel, batch in bank.batches(list(range(bank.n)), batch_size):
        out[sel] = model(batch).detach().double().cpu()
    return out


# ------------------------------------------------------------------- functionals
def log_z(f: torch.Tensor) -> torch.Tensor:
    """log Z_f = log E_pref[e^{-f}] on the bank (same estimator as _kl_snis)."""
    return torch.logsumexp(-f, dim=0) - math.log(f.numel())


def _sparse_bracket(f: torch.Tensor, bank: Bank, tau: float) -> torch.Tensor:
    """Sparse-preference bracket: bracket_i = -n * dL_DPO/df_i  (float64).

    L_DPO = (1/m) sum_pairs -log σ(tau (f_l - f_w))  -- the pair-mean objective the SGD
    control minimizes -- with p_ref uniform on the bank.  For the dense mode the same
    identity gives the per-stratum 1/n_s normalization (pi_s = n_s/n cancels), so this is
    the one rule that reduces to the Phase I formula on a complete pair graph:
        bracket_i = (n tau / m) [ sum_{pairs i=l} σ(tau (f_w - f_i))
                                - sum_{pairs i=w} σ(tau (f_i - f_l)) ]
    i.e. the sums are normalized by the MEAN degree m/n,
    not by the per-node labeled-partner count.
    """
    w, l = bank.pairs[:, 0], bank.pairs[:, 1]
    s = torch.sigmoid(tau * (f[w] - f[l]))          # σ(tau (f_w - f_l)) per pair
    br = torch.zeros_like(f)
    br.index_add_(0, l, s)                          # i = loser  : + σ(tau (f_w - f_i))
    br.index_add_(0, w, -s)                         # i = winner : - σ(tau (f_i - f_l))
    return br * (bank.n * tau / bank.m)


def dpo_functional_derivative(f: torch.Tensor, bank: Bank, tau: float,
                              clip: float) -> tuple[torch.Tensor, dict]:
    """eq. (2) at q ∝ e^{-f} p_ref, evaluated on every bank material (float64).

    Returns (clipped δF/δq, diagnostics). Inner expectations run over the
    same-N stratum (deviation 2); the normalization Z_f is global.
    Sparse mode: bracket from the labeled pairs (see _sparse_bracket).
    """
    f = f.double()
    lz = log_z(f)
    bracket = torch.zeros_like(f)
    if bank.sparse:
        bracket = _sparse_bracket(f, bank, tau)
    for _, (idx, P) in bank.strata.items():
        P = P.cpu()
        fs = f[idx]
        n_s = fs.numel()
        d = fs[:, None] - fs[None, :]                      # d[i, j] = f_i - f_j
        # x = i wins against x_l = j:   σ(tau (f_i - f_j)) * P[i, j]
        win = (torch.sigmoid(tau * d) * P).sum(1) / n_s
        # x = i loses against x_w = j:  σ(tau (f_j - f_i)) * P[j, i]
        lose = (torch.sigmoid(-tau * d) * P.t()).sum(1) / n_s
        bracket[idx] = tau * (lose - win)
    log_inv = f + lz                                       # log Inv(f, x)
    # log-space product, exponent capped well below float64 overflow
    g = bracket * torch.exp(torch.clamp(log_inv, max=60.0))
    g_clipped = g.clamp(-clip, clip)
    diag = {
        "log_Z": float(lz),
        "log_inv_min": float(log_inv.min()), "log_inv_max": float(log_inv.max()),
        "bracket_abs_mean": float(bracket.abs().mean()),
        "dFdq_abs_mean_raw": float(g.abs().mean()),
        "dFdq_abs_max_raw": float(g.abs().max()),
        "clip_fraction": float((g.abs() > clip).double().mean()),
    }
    return g_clipped, diag


def dpo_objective(f: torch.Tensor, bank: Bank, tau: float, beta: float) -> dict:
    """True (empirical) objective on the bank: L_DPO(tau) + beta KL(q || p_ref).

    L_DPO = - sum_s pi_s (1/n_s^2) sum_{i,j} log σ(tau (f_j - f_i)) P[i, j]
    (Kawata's L_DPO with x_w, x_l ~ p_ref; ordered pairs, ties contribute 0).
    KL   = - E_q[f] - log Z_f with SNIS weights (same estimator as _kl_snis).
    """
    f = f.double()
    l_dpo = 0.0
    if bank.sparse:
        w, l = bank.pairs[:, 0], bank.pairs[:, 1]
        l_dpo = float(-F.logsigmoid(tau * (f[l] - f[w])).mean())
    for _, (idx, P) in bank.strata.items():
        P = P.cpu()
        fs = f[idx]
        n_s = fs.numel()
        d = fs[None, :] - fs[:, None]                      # d[i, j] = f_j - f_i
        l_s = -(F.logsigmoid(tau * d) * P).sum() / (n_s * n_s)
        l_dpo += float(l_s) * n_s / bank.n                 # pi_s weight
    lz = log_z(f)
    w = torch.softmax(-f, dim=0)
    kl = float(-(w * f).sum() - lz)
    return {"L_dpo": l_dpo, "KL": kl, "L_total": l_dpo + beta * kl, "log_Z": float(lz),
            "f_mean": float(f.mean()), "f_std": float(f.std())}


def sign_accuracy(f: torch.Tensor, bank: Bank) -> float:
    """fraction of decided same-stratum pairs where f(loser) > f(winner)."""
    f = f.double()
    agree = tot = 0.0
    if bank.sparse:
        w, l = bank.pairs[:, 0], bank.pairs[:, 1]
        return float((f[l] > f[w]).double().mean())
    for _, (idx, P) in bank.strata.items():
        P = P.cpu()
        fs = f[idx]
        d = fs[None, :] - fs[:, None]                      # f_j - f_i, i wins
        agree += float(((d > 0).double() * P).sum())
        tot += float(P.sum())
    return agree / max(tot, 1.0)


# ------------------------------------------------------------------------ arms
def build_model_and_opt(args):
    model = CrystalPotential.from_base_model(args.model_path, device=args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    return model, opt


def run_da(args, bank: Bank, config: dict, out_dir: Path):
    model, opt = build_model_and_opt(args)
    history = []
    f_k = eval_bank(model, bank)                            # f_1 ≈ 0 by init
    obj = dpo_objective(f_k, bank, args.dpo_temp, args.beta_reg)
    history.append({"iter": 0, "phase": "init", **obj, "sign_acc": sign_accuracy(f_k, bank)})
    print(f"[train_da] iter0 (f_1): L_dpo={obj['L_dpo']:.5f} KL={obj['KL']:.5f} "
          f"|f| mean={f_k.abs().mean():.4f}")

    for k in range(1, args.n_da_iters + 1):
        t0 = time.time()
        g, diag = dpo_functional_derivative(f_k, bank, args.dpo_temp, args.clip)
        # eq. (47), beta = beta'
        target = (k / (k + 2)) * f_k + (2.0 / (args.beta_reg * (k + 2))) * g
        target_dev = target.float().to(args.device)

        rng = np.random.default_rng(args.seed * 1000 + k)
        model.train()
        mse_last = None
        for ep in range(args.epochs_per_iter):
            order = rng.permutation(bank.n).tolist()
            agg, n_seen = 0.0, 0
            for sel, batch in bank.batches(order, args.batch_size):
                pred = model(batch)
                loss = F.mse_loss(pred, target_dev[sel])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                agg += loss.item() * len(sel)
                n_seen += len(sel)
            mse_last = agg / n_seen
            if (ep + 1) % 20 == 0 or ep == args.epochs_per_iter - 1:
                print(f"[train_da]   iter{k} ep{ep:03d} mse={mse_last:.5f}")

        f_k = eval_bank(model, bank)                        # f_{k+1}
        resid = f_k - target
        r2 = 1.0 - float(resid.var() / max(float(target.var()), 1e-12))
        obj = dpo_objective(f_k, bank, args.dpo_temp, args.beta_reg)
        row = {"iter": k, "phase": "da", **obj, **diag,
               "target_abs_mean": float(target.abs().mean()),
               "target_std": float(target.std()),
               "regression_mse_final_epoch": mse_last,
               "regression_r2_on_bank": r2,
               "sign_acc": sign_accuracy(f_k, bank),
               "epochs": args.epochs_per_iter, "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(f"[train_da] iter{k} (f_{k + 1}): L_dpo={obj['L_dpo']:.5f} KL={obj['KL']:.5f} "
              f"L={obj['L_total']:.5f} sign_acc={row['sign_acc']:.4f} "
              f"clip={diag['clip_fraction']:.3f} logZ={diag['log_Z']:.3f} "
              f"R2={r2:.4f} ({row['sec']}s)")
        save_potential(model, out_dir / f"potential_iter{k}.pt", epoch=k,
                       eps_a=None, config={**config, "da_iter": k})
    save_potential(model, out_dir / "potential_final.pt", epoch=args.n_da_iters,
                   eps_a=None, config={**config, "da_iter": args.n_da_iters})
    return history


def run_sgd(args, bank: Bank, config: dict, out_dir: Path):
    model, opt = build_model_and_opt(args)
    history = []
    f0 = eval_bank(model, bank)
    obj = dpo_objective(f0, bank, args.dpo_temp, args.beta_reg)
    history.append({"epoch": 0, "phase": "init", **obj, "sign_acc": sign_accuracy(f0, bank)})
    print(f"[train_da:sgd] ep0: L_dpo={obj['L_dpo']:.5f} KL={obj['KL']:.5f}")

    rng = np.random.default_rng(args.seed * 1000)
    strata = [(idx.tolist(), P) for _, (idx, P) in bank.strata.items()]
    for ep in range(1, args.sgd_epochs + 1):
        t0 = time.time()
        chunks = []
        if bank.sparse:
            # pair batches (sgd_batch pairs each): DPO term = mean over the batch pairs,
            # KL term = in-batch SNIS over the distinct structures of those pairs.
            perm = rng.permutation(bank.m)
            for i in range(0, bank.m, args.sgd_batch):
                pr = bank.pairs[perm[i:i + args.sgd_batch]]
                sel = sorted(set(pr.flatten().tolist()))
                pos = {j: k for k, j in enumerate(sel)}
                wi = torch.tensor([pos[int(a)] for a in pr[:, 0]], dtype=torch.long)
                li = torch.tensor([pos[int(a)] for a in pr[:, 1]], dtype=torch.long)
                chunks.append((sel, (wi, li)))
        else:
            # stratum-grouped batches: every chunk is one N-stratum, in-batch ordered pairs
            for idx, P in strata:
                perm = rng.permutation(len(idx))
                for i in range(0, len(idx), args.sgd_batch):
                    loc = perm[i:i + args.sgd_batch]
                    if len(loc) >= 2:
                        chunks.append(([idx[j] for j in loc], P[loc][:, loc]))
            rng.shuffle(chunks)
        model.train()
        agg = {"L_dpo": 0.0, "KL": 0.0, "n": 0}
        for sel, P in chunks:
            batch = Batch.from_data_list([bank.datas[j] for j in sel]).to(args.device)
            f = model(batch)
            n_b = f.numel()
            if bank.sparse:
                wi, li = P
                l_dpo = -F.logsigmoid(args.dpo_temp * (f[li.to(f.device)]
                                                       - f[wi.to(f.device)])).mean()
            else:
                d = f[None, :] - f[:, None]                    # f_j - f_i
                l_dpo = -(F.logsigmoid(args.dpo_temp * d) * P.float()).sum() / (n_b * n_b)
            lz = torch.logsumexp(-f, 0) - math.log(n_b)
            w = torch.softmax(-f, 0)
            kl = -(w * f).sum() - lz                           # in-batch SNIS
            loss = l_dpo + args.beta_reg * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            agg["L_dpo"] += l_dpo.item()
            agg["KL"] += kl.item()
            agg["n"] += 1
        row = {"epoch": ep, "phase": "sgd",
               "batch_L_dpo": agg["L_dpo"] / agg["n"], "batch_KL": agg["KL"] / agg["n"],
               "sec": round(time.time() - t0, 1)}
        if ep % args.epochs_per_iter == 0 or ep == args.sgd_epochs:
            fb = eval_bank(model, bank)
            row.update(dpo_objective(fb, bank, args.dpo_temp, args.beta_reg))
            row["sign_acc"] = sign_accuracy(fb, bank)
            k = ep // args.epochs_per_iter
            save_potential(model, out_dir / f"potential_ep{ep:03d}.pt", epoch=ep,
                           eps_a=None, config={**config, "sgd_epoch": ep,
                                               "paired_da_iter": k})
            print(f"[train_da:sgd] ep{ep:03d}: L_dpo={row['L_dpo']:.5f} KL={row['KL']:.5f} "
                  f"L={row['L_total']:.5f} sign_acc={row['sign_acc']:.4f} ({row['sec']}s)")
        elif ep % 10 == 0:
            print(f"[train_da:sgd] ep{ep:03d}: batch L_dpo={row['batch_L_dpo']:.5f} "
                  f"KL={row['batch_KL']:.5f} ({row['sec']}s)")
        history.append(row)
    save_potential(model, out_dir / "potential_final.pt", epoch=args.sgd_epochs,
                   eps_a=None, config={**config, "sgd_epoch": args.sgd_epochs})
    return history


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank_pt", required=True)
    ap.add_argument("--model_path", required=True,
                    help="Hydra run dir of the base DiffCSP (decoder init + config)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--optimizer", choices=["da", "sgd"], default="da")
    ap.add_argument("--dpo_temp", type=float, default=1.0,
                    help="Kawata's γ (DPO temperature). NOT the Hölder γ=0.3.")
    ap.add_argument("--beta_reg", type=float, default=0.04,
                    help="Kawata's β = β' (KL regularization); paper uses 0.04-0.2")
    ap.add_argument("--n_da_iters", type=int, default=3,
                    help="number of DA regressions (= Fig. 3 'iter' = Alg. 4.1 K - 1)")
    ap.add_argument("--epochs_per_iter", type=int, default=100)
    ap.add_argument("--sgd_epochs", type=int, default=None,
                    help="control arm epochs; default n_da_iters * epochs_per_iter")
    ap.add_argument("--clip", type=float, default=20.0,
                    help="clip δF/δq at ±clip (Kawata App. D.2 used ±20)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=32,
                    help="structures per regression batch (DA arm)")
    ap.add_argument("--sgd_batch", type=int, default=64,
                    help="structures per stratum-grouped batch (SGD arm)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.sgd_epochs is None:
        args.sgd_epochs = args.n_da_iters * args.epochs_per_iter

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_da] out_dir: {out_dir.resolve()}  (git {_git_sha()})")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    bank = Bank(args.bank_pt, args.device)
    if bank.sparse:
        n_pairs = bank.m
        print(f"[train_da] bank: {bank.n} materials, SPARSE preference: {n_pairs} labeled "
              f"pairs, mean degree {2 * n_pairs / bank.n:.2f} ({args.bank_pt})")
        deviations = ["p_ref := empirical measure of the structures in the labeled pairs",
                      "preference := the labeled pairs only (sparse support; no "
                      "descriptor function, no strata); bracket normalized by the mean "
                      "degree m/n so that it is -n dL/df of the pair-mean DPO loss",
                      "sgd arm: pair batches, KL term = in-batch SNIS"]
    else:
        n_pairs = sum(int(P.sum()) for _, (_, P) in bank.strata.items())
        print(f"[train_da] bank: {bank.n} materials, {len(bank.strata)} strata, "
              f"{n_pairs} decided ordered pairs ({args.bank_pt})")
        deviations = ["p_ref := empirical training-fold bank",
                      "inner expectations within same-N stratum",
                      "tie rule identical to build_phonon_pairs.py",
                      "preference is a descriptor function, not a human label",
                      "sgd arm KL term = in-batch SNIS"]

    config = {**vars(args), "git_sha": _git_sha(),
              "margin_scale": f"da_temp{args.dpo_temp}_beta{args.beta_reg}",
              "hoelder_gamma": None, "pref_mode": "sparse" if bank.sparse else "dense",
              "bank_meta": bank.meta, "n_bank": bank.n, "n_decided_pairs": n_pairs,
              "iteration_convention": "n_da_iters = number of regressions = Fig.3 iter "
                                      "= Alg.4.1 K - 1",
              "deviations": deviations}
    with open(out_dir / "config.json", "w") as fh:
        json.dump(config, fh, indent=2, default=str)

    t0 = time.time()
    if args.optimizer == "da":
        history = run_da(args, bank, config, out_dir)
    else:
        history = run_sgd(args, bank, config, out_dir)
    with open(out_dir / "history.json", "w") as fh:
        json.dump(history, fh, indent=2)
    print(f"[train_da] final -> {out_dir / 'potential_final.pt'} "
          f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
