#!/usr/bin/env python3
"""D-5: unblind + pre-registered analysis of the ds-v10 human blind A/B (P19-P23).

Run once,
after collection is complete (the blind map is opened here for the first time).

Inputs (read-only):
  --export      final JSONL export (CFS ab-eval/dsv10_exports/responses_final_*.jsonl)
  --blind_dir   CFS blind map dir (structures_map.csv / pairs_map.csv)
  --rater       primary rater id (registered primary = one single pass)
Outputs (--out, default results/2026-08-23_d1_blind/):
  decoded_pairs.csv   one row per ORIGINAL pair: arms, block, human + function verdicts
  results.json        every registered quantity (P19-P23, sensitivities, descriptives)
  summary.md          the tables for the progress report

Analysis order: P23 (blinding audit) is computed and
printed FIRST, then P19 -> P20 (BH family of 6) -> sensitivities -> P21 -> P22 ->
descriptives. Repeat rows (block 7) never enter P19-P22.

Statistics (all pre-registered):
  one-sided exact binomial (sign) test vs 0.5 on DECISIVE votes; Wilson 95% CI;
  Benjamini-Hochberg q=0.05 over the 6-test family (P19+P20);
  McNemar exact (two-sided) on discordant human-vs-function pairs (P21);
  CMH (Cochran-Mantel-Haenszel) stratified by G0 structure, early (block 1) vs
  late (blocks 5-6) exposures, structures with >=5 arms (P23);
  cluster bootstrap over G0 indices for the pooled CI.

Run:
  python \
    scripts/analyze_blind_dsv10.py \
    --export <responses.jsonl>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
import os
from pathlib import Path

from scipy.stats import binomtest, chi2, norm

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BLIND = Path(os.environ.get("CRYSTALPREF_DATA", "data")) / "blind_maps/ds-v10_hb4-blind-g0_2026-08"
ARMS = ["HB-RAWc", "HB1-FILT", "HB2-FILT", "HB-RAWv9", "HB3-FILT", "HB4-FILT"]
PRIMARY_ARM = "HB2-FILT"
Z = norm.ppf(0.975)
EPS = 1e-3  # the tie tolerance on W (eV)


# ----------------------------------------------------------------- helpers
def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return p, c - h, c + h


def one_sided_p(k: int, n: int) -> float:
    return float(binomtest(k, n, 0.5, alternative="greater").pvalue) if n else float("nan")


def bh(pvals: dict[str, float], q: float = 0.05) -> dict[str, bool]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    rejected, thresh_hit = {}, 0
    for i, (_, p) in enumerate(items, 1):
        if p <= q * i / m:
            thresh_hit = i
    for i, (k, _) in enumerate(items, 1):
        rejected[k] = i <= thresh_hit
    return rejected


def as_w(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.inf


def func_verdict(wa: dict, wg: dict) -> tuple[str | None, str | None]:
    """(extended, current) verdict in {'arm','G0','tie'} / None (=undefined).

    extended: w0.2 with inf as WORST; both-inf -> w0.5 -> w1.0 -> tie.
    current : both in_window_w0.2 and finite at w0.2, else undefined.
    """
    def decide(col: str) -> str | None:
        a, g = as_w(wa[col]), as_w(wg[col])
        if math.isinf(a) and math.isinf(g):
            return None
        if math.isinf(g):
            return "arm"
        if math.isinf(a):
            return "G0"
        if abs(a - g) < EPS:
            return "tie"
        return "arm" if a < g else "G0"

    ext = None
    for col in ("W_w0.2", "W_w0.5", "W_w1.0"):
        ext = decide(col)
        if ext is not None:
            break
    if ext is None:
        ext = "tie"
    cur = None
    if wa["in_window_w0.2"] == "True" and wg["in_window_w0.2"] == "True":
        a, g = as_w(wa["W_w0.2"]), as_w(wg["W_w0.2"])
        if math.isfinite(a) and math.isfinite(g):
            cur = "tie" if abs(a - g) < EPS else ("arm" if a < g else "G0")
    return ext, cur


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar on discordant counts b (human arm / func G0) vs c."""
    n = b + c
    return float(binomtest(b, n, 0.5, alternative="two-sided").pvalue) if n else float("nan")


def cmh(strata: list[tuple[int, int, int, int]]) -> tuple[float, float, float]:
    """CMH test over 2x2 strata (a=early armwin, b=early G0win, c=late armwin, d=late G0win).
    Returns (MH common odds ratio, chi2 statistic, two-sided p)."""
    num = den = 0.0
    or_num = or_den = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n < 2:
            continue
        r1, r2, c1, c2 = a + b, c + d, a + c, b + d
        if r1 == 0 or r2 == 0 or c1 == 0 or c2 == 0:
            or_num += a * d / n
            or_den += b * c / n
            continue
        e = r1 * c1 / n
        v = r1 * r2 * c1 * c2 / (n * n * (n - 1))
        num += a - e
        den += v
        or_num += a * d / n
        or_den += b * c / n
    stat = num * num / den if den > 0 else float("nan")
    p = float(chi2.sf(stat, 1)) if den > 0 else float("nan")
    or_mh = or_num / or_den if or_den > 0 else float("inf")
    return or_mh, stat, p


def cluster_boot_ci(rows: list[tuple[str, int]], reps: int = 4000, seed: int = 7) -> tuple[float, float]:
    """Percentile CI of the pooled win rate, resampling G0 INDICES (clusters)."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for idx, win in rows:
        by[idx].append(win)
    keys = list(by)
    ests = []
    for _ in range(reps):
        s = [by[k] for k in (rng.choice(keys) for _ in keys)]
        flat = [w for grp in s for w in grp]
        ests.append(sum(flat) / len(flat))
    ests.sort()
    return ests[int(0.025 * reps)], ests[int(0.975 * reps) - 1]


# -------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--blind_dir", type=Path, default=DEFAULT_BLIND)
    ap.add_argument("--rater", required=True)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "2026-08-23_d1_blind")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    smap = {r["structure_id"]: r for r in csv.DictReader(open(args.blind_dir / "structures_map.csv"))}
    pmap = {r["pair_id"]: r for r in csv.DictReader(open(args.blind_dir / "pairs_map.csv"))}

    rows = [json.loads(l) for l in open(args.export) if l.strip()]
    rows = [r for r in rows if r["rater_id"] == args.rater]
    assert len(rows) == len(pmap) == 674, (len(rows), len(pmap))
    assert len({r["pair_id"] for r in rows}) == 674

    # ---- decode every response ----
    dec = {}
    for r in rows:
        pm = pmap[r["pair_id"]]
        arm = pm["contrast"].split("_vs_")[1]
        sid_arm = pm["structure_id_a"] if pm["arm_a"] != "G0" else pm["structure_id_b"]
        sid_g0 = pm["structure_id_b"] if pm["arm_a"] != "G0" else pm["structure_id_a"]
        human = "tie"
        if r["choice"] in ("A", "B"):
            human = "arm" if r["winner"] == sid_arm else "G0"
            assert r["winner"] in (sid_arm, sid_g0)
        ext, cur = func_verdict(smap[sid_arm], smap[sid_g0])
        dec[r["pair_id"]] = {
            "pair_id": r["pair_id"], "arm": arm, "index": pm["index"],
            "block": int(pm["block_id"]), "is_repeat": pm["is_repeat"] == "True",
            "original_pair_id": pm["original_pair_id"],
            "human": human, "confidence": r.get("confidence"),
            "left_vote": (r["winner"] == r["presented_left"]) if human != "tie" else None,
            "func_ext": ext, "func_cur": cur,
            "W02_arm": smap[sid_arm]["W_w0.2"], "W02_g0": smap[sid_g0]["W_w0.2"],
            "timestamp": r.get("timestamp", ""),
        }
    orig = [d for d in dec.values() if not d["is_repeat"]]
    reps = [d for d in dec.values() if d["is_repeat"]]
    assert len(orig) == 644 and len(reps) == 30
    R: dict = {"rater": args.rater, "n_original": len(orig), "n_repeat": len(reps)}

    def wr_block(sub: list[dict], key: str = "human") -> dict:
        dv = [d for d in sub if d[key] in ("arm", "G0")]
        k = sum(1 for d in dv if d[key] == "arm")
        p, lo, hi = wilson(k, len(dv))
        return {"n_all": len(sub), "n_decisive": len(dv), "wins": k, "wr": p, "ci": [lo, hi],
                "ties": len(sub) - len(dv), "p_one_sided": one_sided_p(k, len(dv))}

    # ================================================================ P23 first
    print("\n===== P23 -- blinding audit (read BEFORE any win rate) =====")
    by_block = {m: wr_block([d for d in orig if d["block"] == m]) for m in range(1, 7)}
    R["P23_wr_by_block"] = by_block
    for m, v in by_block.items():
        print(f"  block {m}: WR {v['wr']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}]  "
              f"decisive {v['n_decisive']}/{v['n_all']} (ties {v['ties']})")
    # stratified CMH: structures with >=5 arms; early = block 1, late = blocks 5-6
    arms_per_idx = Counter(d["index"] for d in orig)
    strata = []
    for idx, cnt in arms_per_idx.items():
        if cnt < 5:
            continue
        e = [d for d in orig if d["index"] == idx and d["block"] == 1 and d["human"] != "tie"]
        l = [d for d in orig if d["index"] == idx and d["block"] in (5, 6) and d["human"] != "tie"]
        a = sum(1 for d in e if d["human"] == "arm"); b = len(e) - a
        c = sum(1 for d in l if d["human"] == "arm"); dd = len(l) - c
        strata.append((a, b, c, dd))
    or_mh, stat, p23 = cmh(strata)
    early = wr_block([d for d in orig if arms_per_idx[d["index"]] >= 5 and d["block"] == 1])
    late = wr_block([d for d in orig if arms_per_idx[d["index"]] >= 5 and d["block"] in (5, 6)])
    R["P23_cmh"] = {"n_strata": len(strata), "or_mh_early_vs_late": or_mh, "chi2": stat, "p": p23,
                    "early_block1": early, "late_block56": late,
                    "reading": ("flat" if (not math.isnan(p23) and p23 >= 0.05) else
                                ("rising" if late["wr"] > early["wr"] else "falling"))}
    print(f"  CMH (>=5-arm structures, {len(strata)} strata): early WR {early['wr']:.3f} vs late "
          f"{late['wr']:.3f}; MH OR(early/late) {or_mh:.2f}, chi2 {stat:.2f}, p {p23:.3f} -> "
          f"{R['P23_cmh']['reading'].upper()}")
    # repeats: self-consistency + end-of-run drift
    agree = both_dec = 0
    tie_transitions = Counter()
    for d in reps:
        o = dec[d["original_pair_id"]]
        tie_transitions[(o["human"] == "tie", d["human"] == "tie")] += 1
        if o["human"] != "tie" and d["human"] != "tie":
            both_dec += 1
            agree += o["human"] == d["human"]
    R["P23_repeats"] = {"n": len(reps), "both_decisive": both_dec, "agree": agree,
                        "self_consistency": agree / both_dec if both_dec else float("nan"),
                        "tie_transitions(orig_tie,rep_tie)": {str(k): v for k, v in tie_transitions.items()}}
    print(f"  repeats: self-consistency {agree}/{both_dec} = "
          f"{R['P23_repeats']['self_consistency']:.2f}; tie transitions {dict(tie_transitions)}")
    # side bias from ALL decisive responses
    lv = [d["left_vote"] for d in dec.values() if d["left_vote"] is not None]
    p, lo, hi = wilson(sum(lv), len(lv))
    R["side_bias_left_vote"] = {"n": len(lv), "rate": p, "ci": [lo, hi]}
    print(f"  side bias: P(vote=left) {p:.3f} [{lo:.3f},{hi:.3f}] n={len(lv)}")
    # block-1 clean-blind sensitivity
    R["block1_clean_pooled"] = by_block[1]
    print(f"  block-1 clean-blind pooled WR {by_block[1]['wr']:.3f} "
          f"[{by_block[1]['ci'][0]:.3f},{by_block[1]['ci'][1]:.3f}] (decisive {by_block[1]['n_decisive']})")

    # ================================================================ P19 / P20
    print("\n===== P19 (primary) + P20 (BH family of 6) =====")
    per_arm = {a: wr_block([d for d in orig if d["arm"] == a]) for a in ARMS}
    rej = bh({a: per_arm[a]["p_one_sided"] for a in ARMS})
    for a in ARMS:
        per_arm[a]["bh_rejected_q05"] = rej[a]
        tag = "PRIMARY P19" if a == PRIMARY_ARM else "P20"
        v = per_arm[a]
        verdict = "SIGNIFICANT" if v["ci"][0] > 0.5 else ("UNRESOLVED" if v["ci"][1] > 0.5 else "BELOW 0.5")
        print(f"  {a:<9} {tag:<11} WR {v['wr']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] "
              f"wins {v['wins']}/{v['n_decisive']} (ties {v['ties']}) p1={v['p_one_sided']:.4f} "
              f"BH:{'reject' if rej[a] else 'keep'}  -> {verdict}")
    R["per_arm_primary"] = per_arm

    # ---- sensitivities (per arm) ----
    sens = {}
    for a in ARMS:
        sub = [d for d in orig if d["arm"] == a]
        dv = [d for d in sub if d["human"] != "tie"]
        wins = sum(1 for d in dv if d["human"] == "arm")
        ties = len(sub) - len(dv)
        cw = sum((d["confidence"] or 1) for d in dv if d["human"] == "arm")
        ct = sum((d["confidence"] or 1) for d in dv)
        hi2 = [d for d in dv if (d["confidence"] or 0) >= 2]
        hi3 = [d for d in dv if (d["confidence"] or 0) >= 3]
        sens[a] = {
            "tie_half": (wins + 0.5 * ties) / len(sub),
            "conf_weighted": cw / ct if ct else float("nan"),
            "conf>=2": wr_block(hi2), "conf=3": wr_block(hi3),
        }
    R["sensitivity"] = sens

    # ================================================================ P21
    print("\n===== P21 -- human vs function (extended, w0.2), McNemar =====")
    p21 = {}
    for a in ARMS + ["pooled"]:
        sub = [d for d in orig if (a == "pooled" or d["arm"] == a)
               and d["human"] != "tie" and d["func_ext"] != "tie"]
        agree = sum(1 for d in sub if d["human"] == d["func_ext"])
        b = sum(1 for d in sub if d["human"] == "arm" and d["func_ext"] == "G0")
        c = sum(1 for d in sub if d["human"] == "G0" and d["func_ext"] == "arm")
        p21[a] = {"n": len(sub), "agreement": agree / len(sub) if sub else float("nan"),
                  "discordant_human_arm_func_g0": b, "discordant_human_g0_func_arm": c,
                  "mcnemar_p": mcnemar(b, c),
                  "func_ext_wr": wr_block([d for d in orig if a == "pooled" or d["arm"] == a], "func_ext")["wr"]}
        print(f"  {a:<9} n={len(sub):>3} agree {p21[a]['agreement']:.3f}  discordant {b} vs {c}  "
              f"McNemar p {p21[a]['mcnemar_p']:.3f}  (func-ext WR {p21[a]['func_ext_wr']:.3f})")
    R["P21"] = p21

    # ================================================================ P22
    print("\n===== P22 -- pairs the CURRENT estimator drops =====")
    dropped = [d for d in orig if d["func_cur"] is None]
    kept = [d for d in orig if d["func_cur"] is not None]
    R["P22"] = {"dropped": wr_block(dropped), "kept": wr_block(kept),
                "dropped_per_arm": {a: wr_block([d for d in dropped if d["arm"] == a]) for a in ARMS},
                "kept_per_arm": {a: wr_block([d for d in kept if d["arm"] == a]) for a in ARMS}}
    for k in ("dropped", "kept"):
        v = R["P22"][k]
        print(f"  {k:<8} n={v['n_all']:>3} WR {v['wr']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] "
              f"decisive {v['n_decisive']}")
    # function-side current-estimator WR on kept pairs (for the h4 figure)
    R["P22"]["kept_func_cur"] = wr_block(kept, "func_cur")

    # ================================================================ descriptives
    print("\n===== descriptives =====")
    pooled = wr_block(orig)
    lo_b, hi_b = cluster_boot_ci([(d["index"], 1 if d["human"] == "arm" else 0)
                                  for d in orig if d["human"] != "tie"])
    pooled["ci_cluster_boot"] = [lo_b, hi_b]
    R["pooled"] = pooled
    print(f"  pooled WR {pooled['wr']:.3f}  naive Wilson [{pooled['ci'][0]:.3f},{pooled['ci'][1]:.3f}]  "
          f"cluster-boot [{lo_b:.3f},{hi_b:.3f}]  decisive {pooled['n_decisive']}/644 (ties {pooled['ties']})")
    R["tie_rate_original"] = pooled["ties"] / 644
    R["func_ext_per_arm"] = {a: wr_block([d for d in orig if d["arm"] == a], "func_ext") for a in ARMS}
    R["func_cur_per_arm"] = {a: wr_block([d for d in orig if d["arm"] == a and d["func_cur"]], "func_cur")
                             for a in ARMS}
    conf_agree = {}
    for cval in (1, 2, 3):
        sub = [d for d in orig if d["human"] != "tie" and d["func_ext"] != "tie" and d["confidence"] == cval]
        conf_agree[cval] = {"n": len(sub),
                            "agreement": sum(d["human"] == d["func_ext"] for d in sub) / len(sub) if sub else None}
    R["agreement_by_confidence"] = conf_agree
    print("  agreement by confidence:", {k: (v['n'], round(v['agreement'], 3) if v['agreement'] else None)
                                         for k, v in conf_agree.items()})

    # ---- write outputs ----
    with open(args.out / "decoded_pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(next(iter(dec.values())).keys()))
        w.writeheader(); w.writerows(dec.values())
    (args.out / "results.json").write_text(json.dumps(R, indent=2, default=str) + "\n")
    print(f"\nwrote {args.out}/decoded_pairs.csv + results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
