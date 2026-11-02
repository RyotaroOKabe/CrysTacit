"""Judgement for the high-kappa phonon arms (frozen before the new arm was generated).

Inputs per seed: the MatterSim scored rows (`<arm>_rows.jsonl`, P46 scorer format) of the arm
and of G0, and the validity JSONs (`validity.py`). Per index i (the arms are noise-paired with
G0): winner = higher omega_ac_max.

  primary (conditional, sec 11.3):
    if the arm-vs-G0 differences of (a) validity rate and (b) unscorable-among-valid rate both
    have 95% CIs containing 0 -> WR over indices where BOTH are valid and scored;
    else -> locked sec 4e rule: invalid / unscorable ranked last, denominator = attempts.
  always reported: the other estimator, per-seed WR, validity rates + breakdown, unscorable
  rates, head-to-head (both scored, ignoring validity), shortcut descriptives, v_rms rho.

    python scripts/judge_highkappa.py \
        --arm_label SGD --seeds 42 43 44 \
        --arm_rows "<dir>/DDO-sgd_b0.2_s{S}_rows.jsonl" --g0_rows "<dir>/G0-s{S}_rows.jsonl" \
        --arm_val "<dir>/validity_DDO-sgd_b0.2_s{S}.json" --g0_val "<dir>/validity_G0-s{S}.json" \
        --out <dir>/judgment_SGD.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

DESC = "omega_ac_max"


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def newcombe_diff(k1, n1, k2, n2):
    """95% CI for p1 - p2 (Newcombe method 10)."""
    if n1 == 0 or n2 == 0:
        return (float("nan"), float("nan"))
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    return (float(p1 - p2 - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)),
            float(p1 - p2 + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)))


def load_rows(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            d[int(r["index"])] = r
    return d


def load_val(path):
    j = json.loads(Path(path).read_text())
    return {int(r["index"]): r for r in j["rows"] if r["index"] is not None}, j


def scored(r):
    return bool(r and r.get("descriptors") and r["descriptors"].get(DESC) is not None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm_label", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--arm_rows", required=True); ap.add_argument("--g0_rows", required=True)
    ap.add_argument("--arm_val", required=True); ap.add_argument("--g0_val", required=True)
    ap.add_argument("--n_attempts", type=int, default=200, help="generation attempts per seed (denominator)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    per_seed, pooled = {}, {"n_att": 0, "win_last": 0.0, "n_bv": 0, "win_bv": 0.0, "n_hh": 0, "win_hh": 0.0,
                            "arm_valid": 0, "g0_valid": 0, "arm_unsc": 0, "arm_valid_n": 0, "g0_unsc": 0, "g0_valid_n": 0,
                            "arm_expanded": 0, "arm_collapsed": 0, "arm_close": 0, "g0_expanded": 0, "g0_collapsed": 0, "g0_close": 0}
    desc = {"arm": {"mass": [], "n": [], "vpa": [], "omega": [], "v_rms": []}, "g0": {"mass": [], "n": [], "vpa": [], "omega": [], "v_rms": []}}
    for S in a.seeds:
        AR, GR = load_rows(a.arm_rows.format(S=S)), load_rows(a.g0_rows.format(S=S))
        AV, AVj = load_val(a.arm_val.format(S=S)); GV, GVj = load_val(a.g0_val.format(S=S))
        n_att = a.n_attempts
        st = {"n_att": n_att, "win_last": 0.0, "n_bv": 0, "win_bv": 0.0, "n_hh": 0, "win_hh": 0.0}
        for i in range(n_att):
            av, gv = AV.get(i, {}).get("valid", False), GV.get(i, {}).get("valid", False)
            asc, gsc = scored(AR.get(i)), scored(GR.get(i))
            a_ok, g_ok = av and asc, gv and gsc
            if a_ok and g_ok:
                x, y = AR[i]["descriptors"][DESC], GR[i]["descriptors"][DESC]
                w = 1.0 if x > y else 0.0 if x < y else 0.5
                st["n_bv"] += 1; st["win_bv"] += w; st["win_last"] += w
            elif a_ok and not g_ok:
                st["win_last"] += 1.0
            elif g_ok and not a_ok:
                st["win_last"] += 0.0
            else:
                st["win_last"] += 0.5
            if asc and gsc:  # head-to-head ignoring validity (P46-style diagnostic)
                x, y = AR[i]["descriptors"][DESC], GR[i]["descriptors"][DESC]
                st["n_hh"] += 1; st["win_hh"] += 1.0 if x > y else 0.0 if x < y else 0.5
        # rates
        arm_valid = sum(1 for i in range(n_att) if AV.get(i, {}).get("valid")); g0_valid = sum(1 for i in range(n_att) if GV.get(i, {}).get("valid"))
        arm_unsc = sum(1 for i in range(n_att) if AV.get(i, {}).get("valid") and not scored(AR.get(i)))
        g0_unsc = sum(1 for i in range(n_att) if GV.get(i, {}).get("valid") and not scored(GR.get(i)))
        st.update({"arm_valid": arm_valid, "g0_valid": g0_valid, "arm_unsc": arm_unsc, "arm_valid_n": arm_valid,
                   "g0_unsc": g0_unsc, "g0_valid_n": g0_valid,
                   "arm_expanded": AVj["n_expanded"], "arm_collapsed": AVj["n_collapsed"], "arm_close": AVj["n_close_contact"],
                   "g0_expanded": GVj["n_expanded"], "g0_collapsed": GVj["n_collapsed"], "g0_close": GVj["n_close_contact"]})
        st["wr_last"] = st["win_last"] / n_att; st["wr_last_ci"] = wilson(st["win_last"], n_att)
        st["wr_bv"] = st["win_bv"] / st["n_bv"] if st["n_bv"] else float("nan"); st["wr_bv_ci"] = wilson(st["win_bv"], st["n_bv"])
        st["wr_hh"] = st["win_hh"] / st["n_hh"] if st["n_hh"] else float("nan"); st["wr_hh_ci"] = wilson(st["win_hh"], st["n_hh"])
        per_seed[S] = st
        for k in pooled:
            pooled[k] += st[k]
        for tag, R, V in (("arm", AR, AV), ("g0", GR, GV)):
            for i, r in V.items():
                if r.get("valid"):
                    desc[tag]["mass"].append(r["mean_mass"]); desc[tag]["n"].append(r["n"]); desc[tag]["vpa"].append(r["vpa"])
            for i, r in R.items():
                if scored(r):
                    desc[tag]["omega"].append(r["descriptors"][DESC]); desc[tag]["v_rms"].append(r["descriptors"].get("v_rms"))

    n_att = pooled["n_att"]
    val_diff = newcombe_diff(pooled["arm_valid"], n_att, pooled["g0_valid"], n_att)
    unsc_diff = newcombe_diff(pooled["arm_unsc"], pooled["arm_valid_n"], pooled["g0_unsc"], pooled["g0_valid_n"])
    gate_ok = (val_diff[0] <= 0 <= val_diff[1]) and (unsc_diff[0] <= 0 <= unsc_diff[1])
    wr_last, ci_last = pooled["win_last"] / n_att, wilson(pooled["win_last"], n_att)
    wr_bv, ci_bv = pooled["win_bv"] / pooled["n_bv"], wilson(pooled["win_bv"], pooled["n_bv"])
    wr_hh, ci_hh = pooled["win_hh"] / pooled["n_hh"], wilson(pooled["win_hh"], pooled["n_hh"])
    primary = ("both_valid_scored", wr_bv, ci_bv, pooled["n_bv"]) if gate_ok else ("invalid_last", wr_last, ci_last, n_att)
    lo, hi = primary[2]
    verdict = "WIN" if lo > 0.5 else "LOSS" if hi < 0.5 else "NOT_DETECTED"
    om_a, om_g = np.array(desc["arm"]["omega"]), np.array(desc["g0"]["omega"])
    vr = [(o, v) for o, v in zip(desc["arm"]["omega"] + desc["g0"]["omega"], desc["arm"]["v_rms"] + desc["g0"]["v_rms"]) if v is not None]
    rho = spearmanr([x for x, _ in vr], [y for _, y in vr]).correlation if len(vr) > 5 else float("nan")

    res = {"arm": a.arm_label, "seeds": a.seeds, "n_attempts": n_att,
           "gate": {"validity_rate_arm": pooled["arm_valid"] / n_att, "validity_rate_g0": pooled["g0_valid"] / n_att,
                    "validity_diff_ci95": val_diff,
                    "unscorable_rate_arm_among_valid": pooled["arm_unsc"] / max(pooled["arm_valid_n"], 1),
                    "unscorable_rate_g0_among_valid": pooled["g0_unsc"] / max(pooled["g0_valid_n"], 1),
                    "unscorable_diff_ci95": unsc_diff, "both_cis_contain_zero": gate_ok},
           "primary": {"estimator": primary[0], "wr": primary[1], "ci95": list(primary[2]), "n": primary[3], "verdict": verdict},
           "wr_both_valid_scored": {"wr": wr_bv, "ci95": list(ci_bv), "n": pooled["n_bv"]},
           "wr_invalid_last": {"wr": wr_last, "ci95": list(ci_last), "n": n_att},
           "wr_head_to_head_scored_only": {"wr": wr_hh, "ci95": list(ci_hh), "n": pooled["n_hh"]},
           "per_seed": {str(S): {k: (list(v) if isinstance(v, tuple) else v) for k, v in st.items()} for S, st in per_seed.items()},
           "validity_breakdown": {"arm": {"expanded": pooled["arm_expanded"], "collapsed": pooled["arm_collapsed"], "close_contact": pooled["arm_close"]},
                                  "g0": {"expanded": pooled["g0_expanded"], "collapsed": pooled["g0_collapsed"], "close_contact": pooled["g0_close"]}},
           "descriptive": {t: {"mean_mass_median": float(np.median(desc[t]["mass"])), "n_median": float(np.median(desc[t]["n"])),
                               "vpa_median": float(np.median(desc[t]["vpa"])), "omega_median": float(np.median(desc[t]["omega"])),
                               "omega_iqr": [float(np.percentile(desc[t]["omega"], 25)), float(np.percentile(desc[t]["omega"], 75))]}
                           for t in ("arm", "g0")},
           "spearman_omega_vs_v_rms_scored": float(rho)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    g = res["gate"]
    print(f"[{a.arm_label}] validity {g['validity_rate_arm']:.3f} vs G0 {g['validity_rate_g0']:.3f} (diff CI {val_diff[0]:+.3f},{val_diff[1]:+.3f}); "
          f"unscorable|valid {g['unscorable_rate_arm_among_valid']:.3f} vs {g['unscorable_rate_g0_among_valid']:.3f} (diff CI {unsc_diff[0]:+.3f},{unsc_diff[1]:+.3f}); gate {'PASS' if gate_ok else 'FAIL'}")
    print(f"  primary = {primary[0]}: WR {primary[1]:.4f} [{lo:.4f}, {hi:.4f}] n={primary[3]} -> {verdict}")
    print(f"  both-valid-scored {wr_bv:.4f} [{ci_bv[0]:.4f}, {ci_bv[1]:.4f}] n={pooled['n_bv']} | invalid-last {wr_last:.4f} [{ci_last[0]:.4f}, {ci_last[1]:.4f}] n={n_att} | h2h(scored) {wr_hh:.4f} n={pooled['n_hh']}")
    d = res["descriptive"]
    print(f"  arm mass/N/vpa/omega med {d['arm']['mean_mass_median']:.1f}/{d['arm']['n_median']:.0f}/{d['arm']['vpa_median']:.2f}/{d['arm']['omega_median']:.3f}; "
          f"G0 {d['g0']['mean_mass_median']:.1f}/{d['g0']['n_median']:.0f}/{d['g0']['vpa_median']:.2f}/{d['g0']['omega_median']:.3f}; rho(omega,v_rms)={rho:.3f}")


if __name__ == "__main__":
    main()
