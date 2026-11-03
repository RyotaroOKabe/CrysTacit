#!/usr/bin/env python3
"""Tie-mechanism analysis A1-A7 (one-time, EXPLORATORY — post-unblinding).

Inputs: results/2026-08-23_d1_blind/decoded_pairs.csv, the (already opened)
blind map, and the dataset structures.csv (formula). Outputs to
results/2026-08-23_tie_mechanism/: numbers.json + figures t1 / t23 / t4 / t5
(PNG 150 dpi + PDF). No tests, Wilson CIs only (exploratory declaration).

Run:
  python \
    scripts/analyze_tie_mechanism.py
"""

from __future__ import annotations
import argparse

import csv
import json
import math
import random
from collections import defaultdict
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("CRYSTALPREF_DATA", "data"))
BLIND = DATA / "blind_maps/ds-v10_hb4-blind-g0_2026-08"
DSET = DATA / "datasets/ds-v10_hb4-blind-g0_2026-08"
RES_IN = REPO / "results" / "2026-08-23_d1_blind"
OUT = REPO / "results" / "2026-08-23_tie_mechanism"
Z = 1.959964
C_HUMAN, C_EXT, C_CUR = "#2a78d6", "#eb6834", "#1baf7a"  # validated palette (dataviz)
M_HUMAN, M_EXT, M_CUR = "o", "s", "^"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150,
})


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return p, c - h, c + h


def fw(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.inf


def wr_of(sub, key="human"):
    dv = [d for d in sub if d[key] in ("arm", "G0")]
    k = sum(1 for d in dv if d[key] == "arm")
    p, lo, hi = wilson(k, len(dv))
    return {"n": len(sub), "dec": len(dv), "wins": k, "wr": p, "ci": [lo, hi],
            "tie_rate": 1 - len(dv) / len(sub) if sub else float("nan")}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def main():
    global BLIND, DSET, RES_IN, OUT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blind", type=Path, default=BLIND)
    ap.add_argument("--dataset", type=Path, default=DSET)
    ap.add_argument("--inputs", type=Path, default=RES_IN)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    BLIND = a.blind
    DSET = a.dataset
    RES_IN = a.inputs
    OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)
    smap = {r["structure_id"]: r for r in csv.DictReader(open(BLIND / "structures_map.csv"))}
    pmap = {r["pair_id"]: r for r in csv.DictReader(open(BLIND / "pairs_map.csv"))}
    formula = {r["structure_id"]: r["formula"] for r in csv.DictReader(open(DSET / "structures.csv"))}

    P = []
    for r in csv.DictReader(open(RES_IN / "decoded_pairs.csv")):
        if r["is_repeat"] == "True":
            continue
        pm = pmap[r["pair_id"]]
        sa = pm["structure_id_a"] if pm["arm_a"] != "G0" else pm["structure_id_b"]
        sg = pm["structure_id_b"] if pm["arm_a"] != "G0" else pm["structure_id_a"]
        A, G = smap[sa], smap[sg]
        w = {f"{side}{win}": fw(S[f"W_w{win}"]) for side, S in (("a", A), ("g", G)) for win in ("0.2", "0.5", "1.0")}
        inw_a, inw_g = A["in_window_w0.2"] == "True", G["in_window_w0.2"] == "True"
        both_fin = math.isfinite(w["a0.2"]) and math.isfinite(w["g0.2"])
        P.append({
            "arm": r["arm"], "index": r["index"], "block": int(r["block"]),
            "human": r["human"], "conf": int(r["confidence"]) if r["confidence"] else None,
            "ext": r["func_ext"], "cur": r["func_cur"] or None,
            "dW": abs(w["a0.2"] - w["g0.2"]) if both_fin else math.inf,
            "both_fin": both_fin,
            "pattern": ("both_in" if inw_a and inw_g else ("one_in" if inw_a or inw_g else "neither")),
            "inw_side": "arm" if inw_a and not inw_g else ("G0" if inw_g and not inw_a else None),
            "v05": (None if not (math.isfinite(w["a0.5"]) and math.isfinite(w["g0.5"])) or abs(w["a0.5"] - w["g0.5"]) < 1e-3
                    else ("arm" if w["a0.5"] < w["g0.5"] else "G0")),
            "v10": (None if not (math.isfinite(w["a1.0"]) and math.isfinite(w["g1.0"])) or abs(w["a1.0"] - w["g1.0"]) < 1e-3
                    else ("arm" if w["a1.0"] < w["g1.0"] else "G0")),
            "same_formula": formula[sa] == formula[sg],
            "shell": (not (inw_a and inw_g)) and math.isfinite(w["a0.5"]) and math.isfinite(w["g0.5"]),
        })
    assert len(P) == 644
    R = {"n": 644, "exploratory": True}
    fin = [d for d in P if d["both_fin"]]
    print(f"pairs: 644; both-finite at w0.2: {len(fin)}; patterns:",
          {k: sum(1 for d in P if d['pattern'] == k) for k in ('both_in', 'one_in', 'neither')})

    # ---------------- A1: dW distribution + tie response ----------------
    fin_sorted = sorted(fin, key=lambda d: d["dW"])
    qn = 5
    quints = [fin_sorted[i * len(fin_sorted) // qn:(i + 1) * len(fin_sorted) // qn] for i in range(qn)]
    a1 = {"n_finite": len(fin), "frac_dW_lt_0p01": sum(1 for d in fin if d["dW"] < 0.01) / len(fin),
          "same_formula_frac_all": sum(1 for d in P if d["same_formula"]) / len(P),
          "tie_same_formula": wr_of([d for d in P if d["same_formula"]])["tie_rate"],
          "tie_diff_formula": wr_of([d for d in P if not d["same_formula"]])["tie_rate"],
          "quintiles": []}
    for q in quints:
        a1["quintiles"].append({"dW_range": [q[0]["dW"], q[-1]["dW"]], "n": len(q),
                                "tie_rate": wr_of(q)["tie_rate"]})
    a1["tie_inf_layer"] = wr_of([d for d in P if not d["both_fin"]])["tie_rate"]
    R["A1"] = a1
    print("A1 tie by quintile:", [round(x["tie_rate"], 3) for x in a1["quintiles"]],
          "inf layer:", round(a1["tie_inf_layer"], 3),
          "| same-formula frac:", round(a1["same_formula_frac_all"], 3))

    # ---------------- A2: gradients over dW terciles ----------------
    ters = [fin_sorted[i * len(fin_sorted) // 3:(i + 1) * len(fin_sorted) // 3] for i in range(3)]
    a2 = []
    for t in ters:
        agree_set = [d for d in t if d["human"] != "tie" and d["ext"] != "tie"]
        a2.append({"dW_range": [t[0]["dW"], t[-1]["dW"]], "n": len(t),
                   "func_cur": wr_of(t, "cur"), "human": wr_of(t),
                   "agree": (sum(1 for d in agree_set if d["human"] == d["ext"]) / len(agree_set)
                             if agree_set else float("nan")), "n_agree": len(agree_set)})
    R["A2"] = a2
    print("A2 terciles: func_cur", [round(x["func_cur"]["wr"], 3) for x in a2],
          "human", [round(x["human"]["wr"], 3) for x in a2],
          "agree", [round(x["agree"], 3) for x in a2])

    # ---------------- A3 + A4-bis: 2x2 ----------------
    hum_tie = [d for d in P if d["human"] == "tie"]
    hum_dec = [d for d in P if d["human"] != "tie"]
    b_cell = wr_of(hum_dec, "ext")
    a3 = {"func_ext_on_human_tie": wr_of(hum_tie, "ext"), "func_ext_on_human_decisive": b_cell,
          "func_ext_all": wr_of(P, "ext")}
    R["A3"] = a3
    print("A3 func_ext WR: human-tie", round(a3["func_ext_on_human_tie"]["wr"], 3),
          "human-decisive", round(b_cell["wr"], 3), "all", round(a3["func_ext_all"]["wr"], 3))

    # |dW| abstention at the human's rate (0.267 of 644 = 172 pairs; abstain the
    # 172 smallest finite dW -- inf pairs are decidable under ext and never abstained)
    n_abst = len(hum_tie)
    abstained = set(id(d) for d in fin_sorted[:n_abst])
    kept_dw = [d for d in P if id(d) not in abstained]
    t_star = fin_sorted[n_abst - 1]["dW"]
    cell_a = wr_of(kept_dw, "ext")
    cell_c = wr_of(kept_dw, "human")
    twobytwo = {"t_star_eV": t_star,
                "a_func_dwabst": cell_a, "b_func_humanabst": b_cell,
                "c_human_dwabst": cell_c, "d_human_own": wr_of(hum_dec, "human")}
    R["A4bis"] = twobytwo
    print(f"2x2 (abstention 26.7%, t*={t_star:.4f} eV): (a) func|dW {cell_a['wr']:.3f} "
          f"(b) func|human {b_cell['wr']:.3f} (c) human|dW {cell_c['wr']:.3f} (d) human 0.593")

    # ---------------- A4: abstention curves ----------------
    def ext_curve(pairs, fracs):
        fs = sorted([d for d in pairs if d["both_fin"]], key=lambda d: d["dW"])
        out = []
        for f in fracs:
            k = int(round(f * len(pairs)))
            k = min(k, len(fs))
            drop = set(id(d) for d in fs[:k])
            kept = [d for d in pairs if id(d) not in drop]
            out.append((k / len(pairs), wr_of(kept, "ext")["wr"]))
        return out

    fracs = [i / 40 for i in range(0, 25)]  # 0 .. 0.6
    curve = ext_curve(P, fracs)
    # bootstrap band over G0 indices
    by_idx = defaultdict(list)
    for d in P:
        by_idx[d["index"]].append(d)
    keys = list(by_idx)
    rng = random.Random(11)
    boot = []
    for _ in range(600):
        sample = [d for k in (rng.choice(keys) for _ in keys) for d in by_idx[k]]
        boot.append([w for _, w in ext_curve(sample, fracs)])
    lo_band = [sorted(b[i] for b in boot)[int(0.025 * len(boot))] for i in range(len(fracs))]
    hi_band = [sorted(b[i] for b in boot)[int(0.975 * len(boot)) - 1] for i in range(len(fracs))]
    # current-estimator curve (starts at forced abstention 374/644)
    cur_pairs = [d for d in P if d["cur"]]
    cur_curve = []
    cur_sorted = sorted(cur_pairs, key=lambda d: d["dW"])
    for k in range(0, len(cur_pairs) - 20, 10):
        kept = cur_sorted[k:]
        cur_curve.append(((644 - len(kept)) / 644, wr_of(kept, "cur")["wr"]))
    # human 3-point curve
    hpts = []
    for lab, sub in (("ties only", hum_dec),
                     ("+conf1", [d for d in hum_dec if (d["conf"] or 0) >= 2]),
                     ("+conf1-2", [d for d in hum_dec if (d["conf"] or 0) >= 3])):
        v = wr_of(sub, "human")
        hpts.append({"label": lab, "abst": (644 - len(sub)) / 644, "wr": v["wr"], "ci": v["ci"], "n": v["dec"]})
    R["A4"] = {"ext_curve": curve, "band": list(zip(fracs, lo_band, hi_band)),
               "cur_curve": cur_curve, "human_points": hpts}
    # frozen verdict: does the band at each human point's abstention contain the point CI?
    verdicts = []
    for h in hpts:
        i = min(range(len(fracs)), key=lambda j: abs(fracs[j] - h["abst"]))
        lo, hi = lo_band[i], hi_band[i]
        v = "within" if not (h["ci"][0] > hi or h["ci"][1] < lo) else ("above" if h["ci"][0] > hi else "below")
        verdicts.append({"point": h["label"], "band_at_frac": [lo, hi], "verdict": v})
    R["A4"]["verdicts"] = verdicts
    print("A4 verdicts:", [(v["point"], v["verdict"]) for v in verdicts])

    # ---------------- A5: window instability ----------------
    def v02(d):
        if not d["both_fin"] or d["dW"] < 1e-3:
            return None
        return d["cur"] if d["cur"] in ("arm", "G0") else ("arm" if d["dW"] else None)
    unstable, stable = [], []
    for d in P:
        vs = [x for x in (v02(d), d["v05"], d["v10"]) if x]
        if len(vs) >= 2:
            (unstable if len(set(vs)) > 1 else stable).append(d)
    def agree_ext(sub):
        s = [d for d in sub if d["human"] != "tie" and d["ext"] != "tie"]
        return sum(1 for d in s if d["human"] == d["ext"]) / len(s) if s else float("nan")
    R["A5"] = {"n_unstable": len(unstable), "n_stable": len(stable),
               "tie_unstable": wr_of(unstable)["tie_rate"], "tie_stable": wr_of(stable)["tie_rate"],
               "agree_unstable": agree_ext(unstable), "agree_stable": agree_ext(stable)}
    print(f"A5: unstable {len(unstable)} tie {R['A5']['tie_unstable']:.3f} agree {R['A5']['agree_unstable']:.3f} | "
          f"stable {len(stable)} tie {R['A5']['tie_stable']:.3f} agree {R['A5']['agree_stable']:.3f}")

    # ---------------- A6: dilution decomposition at 3 thresholds ----------------
    a6 = []
    for thr in (0.02, 0.05, t_star):
        near = [d for d in P if d["both_fin"] and d["dW"] < thr]
        f = len(near) / 644
        for judge in ("ext", "human"):
            wr_all = wr_of(P, judge)["wr"]
            wr_clear = (wr_all - f * 0.5) / (1 - f) if f < 1 else float("nan")
            a6.append({"thr": thr, "f": f, "judge": judge, "wr_obs": wr_all, "wr_clear_implied": wr_clear})
    R["A6"] = a6

    # ---------------- A7: judgeability strata + funnel ----------------
    strata = {}
    for pat in ("both_in", "one_in", "neither"):
        sub = [d for d in P if d["pattern"] == pat]
        st = {"n": len(sub), "human": wr_of(sub), "decisive_rate": 1 - wr_of(sub)["tie_rate"]}
        if pat == "one_in":
            dec = [d for d in sub if d["human"] != "tie"]
            k = sum(1 for d in dec if d["human"] == d["inw_side"])
            p, lo, hi = wilson(k, len(dec))
            st["human_agrees_with_ext_rule"] = {"k": k, "n": len(dec), "p": p, "ci": [lo, hi]}
        if pat == "neither":
            both = [d for d in sub if d["human"] != "tie" and d["ext"] != "tie"]
            st["human_agrees_tiebreak"] = (sum(1 for d in both if d["human"] == d["ext"]) / len(both)
                                           if both else float("nan"))
            st["n_tiebreak"] = len(both)
        strata[pat] = st
    shell = [d for d in P if d["shell"]]
    sh_both = [d for d in shell if d["human"] != "tie" and d["v05"]]
    strata["shell_w05"] = {"n": len(shell), "human": wr_of(shell),
                           "agree_with_w05_order": (sum(1 for d in sh_both if d["human"] == d["v05"]) / len(sh_both)
                                                    if sh_both else float("nan")), "n_agree": len(sh_both)}
    R["A7"] = strata
    for k, v in strata.items():
        extra = ""
        if "human_agrees_with_ext_rule" in v:
            a = v["human_agrees_with_ext_rule"]
            extra = f"  human picks in-window side {a['k']}/{a['n']} = {a['p']:.3f} [{a['ci'][0]:.3f},{a['ci'][1]:.3f}]"
        if "human_agrees_tiebreak" in v:
            extra = f"  agrees w0.5/w1.0 tiebreak {v['human_agrees_tiebreak']:.3f} (n={v['n_tiebreak']})"
        if "agree_with_w05_order" in v:
            extra = f"  agrees w0.5 order {v['agree_with_w05_order']:.3f} (n={v['n_agree']})"
        print(f"A7 {k:<10} n={v['n']:>3} decisive {1 - v['human']['tie_rate']:.2f} "
              f"human WR {v['human']['wr']:.3f}{extra}")

    # robustness: blocks 1-2 only
    P12 = [d for d in P if d["block"] <= 2]
    R["robust_block12"] = {"n": len(P12), "human": wr_of(P12), "func_ext": wr_of(P12, "ext"),
                           "func_on_hum_dec": wr_of([d for d in P12 if d["human"] != "tie"], "ext")}

    (OUT / "numbers.json").write_text(json.dumps(R, indent=2, default=str) + "\n")

    # ================= figures =================
    # t1: abstention curves
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.axhline(0.5, color=MUTED, ls="--", lw=1, zorder=1)
    ax.grid(axis="y", zorder=0)
    xs = [f for f, _ in curve]
    ax.fill_between(fracs, lo_band, hi_band, color=C_EXT, alpha=0.15, zorder=1,
                    label="function, extended (95% cluster bootstrap)")
    ax.plot(xs, [w for _, w in curve], color=C_EXT, marker=M_EXT, ms=4, lw=2, zorder=2,
            label="function, extended + |ΔW| abstention")
    ax.plot([f for f, _ in cur_curve], [w for _, w in cur_curve], color=C_CUR, marker=M_CUR,
            ms=4, lw=2, zorder=2, label="function, current (starts at forced 58%)")
    hx = [h["abst"] for h in hpts]; hy = [h["wr"] for h in hpts]
    ax.plot(hx, hy, color=C_HUMAN, lw=2, zorder=3)
    for h in hpts:
        ax.plot([h["abst"]] * 2, h["ci"], color=C_HUMAN, lw=2, zorder=3)
        ax.plot(h["abst"], h["wr"], marker=M_HUMAN, color=C_HUMAN, ms=8, mec="white", zorder=4)
        ax.annotate(f"{h['label']}\n{h['wr']:.3f}", (h["abst"], h["wr"]), textcoords="offset points",
                    xytext=(8, 6), fontsize=8, color=INK)
    ax.plot([], [], color=C_HUMAN, marker=M_HUMAN, lw=2, label="human (ties, then low-confidence, abstained)")
    ax.set_xlabel("fraction of the 644 pairs abstained")
    ax.set_ylabel("win rate vs G0 on retained pairs")
    ax.set_ylim(0.44, 0.78); ax.set_xlim(-0.02, 0.75)
    ax.set_title("t1 — selective win rate: |ΔW|-threshold abstention vs the human's own abstention", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "t1_abstention_curve")

    # t23: tie response + gradients
    fig, (a1x, a2x) = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=False)
    qx = list(range(1, qn + 1))
    a1x.grid(axis="y", zorder=0)
    a1x.plot(qx, [q["tie_rate"] for q in a1["quintiles"]], color=C_HUMAN, marker=M_HUMAN, ms=7,
             lw=2, mec="white", zorder=3)
    a1x.bar([qn + 1], [a1["tie_inf_layer"]], width=0.55, color=MUTED, zorder=3)
    for x, q in zip(qx, a1["quintiles"]):
        a1x.text(x, q["tie_rate"] + 0.015, f"{q['tie_rate']:.0%}", ha="center", fontsize=8, color=INK)
    a1x.text(qn + 1, a1["tie_inf_layer"] + 0.015, f"{a1['tie_inf_layer']:.0%}", ha="center", fontsize=8, color=INK)
    a1x.set_xticks(qx + [qn + 1])
    a1x.set_xticklabels([f"Q{i}\n{q['dW_range'][0]:.3f}-{q['dW_range'][1]:.3f}" for i, q in
                         zip(qx, a1["quintiles"])] + ["∞ layer\n(any side out)"], fontsize=7.5)
    a1x.set_ylabel("human tie rate"); a1x.set_ylim(0, 0.45)
    a1x.set_title("t2 — human ties vs function margin |ΔW| (w0.2, both-finite quintiles)", fontsize=9.5, loc="left")
    tx = [1, 2, 3]
    a2x.axhline(0.5, color=MUTED, ls="--", lw=1, zorder=1); a2x.grid(axis="y", zorder=0)
    a2x.plot(tx, [t["func_cur"]["wr"] for t in a2], color=C_CUR, marker=M_CUR, ms=7, lw=2, mec="white", zorder=3, label="function WR (current)")
    a2x.plot(tx, [t["human"]["wr"] for t in a2], color=C_HUMAN, marker=M_HUMAN, ms=7, lw=2, mec="white", zorder=3, label="human WR")
    a2x.plot(tx, [t["agree"] for t in a2], color=C_EXT, marker=M_EXT, ms=7, lw=2, mec="white", zorder=3, label="human-function agreement")
    for x, t in zip(tx, a2):
        for v, c in ((t["func_cur"]["wr"], C_CUR), (t["human"]["wr"], C_HUMAN), (t["agree"], C_EXT)):
            a2x.text(x + 0.06, v, f"{v:.2f}", fontsize=7.5, color=INK, va="center")
    a2x.set_xticks(tx)
    a2x.set_xticklabels([f"T{i}\n{t['dW_range'][0]:.3f}-{t['dW_range'][1]:.3f} eV" for i, t in zip(tx, a2)], fontsize=8)
    a2x.set_ylabel("rate"); a2x.set_ylim(0.35, 1.0)
    a2x.set_title("t3 — gradients over |ΔW| terciles (ds-v5 f5/f6 replication, blind)", fontsize=9.5, loc="left")
    a2x.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "t23_tie_and_gradient")

    # t4: instability
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.grid(axis="x", zorder=0)
    rows = [("window-stable pairs", R["A5"]["tie_stable"], R["A5"]["agree_stable"], R["A5"]["n_stable"]),
            ("window-UNSTABLE pairs", R["A5"]["tie_unstable"], R["A5"]["agree_unstable"], R["A5"]["n_unstable"])]
    for i, (lab, tie, agr, n) in enumerate(rows):
        y = 1 - i
        ax.barh(y + 0.18, tie, height=0.32, color=C_HUMAN, zorder=3)
        ax.barh(y - 0.18, agr, height=0.32, color=C_EXT, zorder=3)
        ax.text(tie + 0.01, y + 0.18, f"tie {tie:.0%}", va="center", fontsize=8, color=INK)
        ax.text(agr + 0.01, y - 0.18, f"agree {agr:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks([1, 0]); ax.set_yticklabels([f"{r[0]}\n(n={r[3]})" for r in rows], fontsize=8.5)
    ax.set_xlim(0, 1.05); ax.set_xlabel("rate")
    ax.set_title("t4 — pairs whose winner flips between windows: more human ties, less agreement", fontsize=9.5, loc="left")
    save(fig, "t4_instability")

    # t5: judgeability funnel + one-in validation
    fig, (f1, f2) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
    f1.grid(axis="x", zorder=0)
    bars = [("function, current estimator", len(cur_pairs), C_CUR),
            ("function, extended estimator", 644, C_EXT),
            ("human (shown pairs)", 644, C_HUMAN),
            ("human decisive votes", len(hum_dec), C_HUMAN)]
    for i, (lab, n, c) in enumerate(bars):
        y = len(bars) - 1 - i
        f1.barh(y, n, height=0.55, color=c, alpha=0.9 if "decisive" not in lab else 0.55, zorder=3)
        f1.text(n + 8, y, str(n), va="center", fontsize=9, color=INK)
    f1.set_yticks(range(len(bars))[::-1]); f1.set_yticklabels([b[0] for b in bars], fontsize=8.5)
    f1.set_xlim(0, 720); f1.set_xlabel("judgeable pairs (of 644)")
    o = strata["one_in"]; nn = strata["neither"]
    f1.set_title(f"t5 — judgeability funnel (one-side-in {o['n']}, both-out {nn['n']})", fontsize=9.5, loc="left")
    f2.axvline(0.5, color=MUTED, ls="--", lw=1, zorder=1); f2.grid(axis="x", zorder=0)
    a = o["human_agrees_with_ext_rule"]
    items = [(2, a["p"], a["ci"], f"one-side-in: human picks the in-window side\n({a['k']}/{a['n']} decisive)"),
             (1, strata["both_in"]["human"]["wr"], strata["both_in"]["human"]["ci"],
              f"both-in: human WR (n={strata['both_in']['n']})"),
             (0, nn["human"]["wr"], nn["human"]["ci"], f"both-out: human WR (n={nn['n']})")]
    for y, v, ci, lab in items:
        f2.plot(ci, [y, y], color=C_HUMAN, lw=2, zorder=2)
        f2.plot(v, y, marker=M_HUMAN, color=C_HUMAN, ms=8, mec="white", zorder=3)
        f2.text(ci[1] + 0.015, y, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
    f2.set_yticks([2, 1, 0]); f2.set_yticklabels([i[3] for i in items], fontsize=7.8)
    f2.set_xlim(0.3, 1.0); f2.set_xlabel("proportion (Wilson 95% CI)")
    f2.set_title("human check of the extended estimator's rulings", fontsize=9.5, loc="left")
    fig.tight_layout()
    save(fig, "t5_judgeability_funnel")

    print(f"\nwrote {OUT}/numbers.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
