#!/usr/bin/env python3
"""D-5: unblind + pre-registered analysis of the ds-v12 label-set blind A/B (P56-P59).

Executes the frozen registration (frozen 2026-08-29, before any scoring existed). Run ONCE after collection
(the ds-v12 blind map is opened here for the first time).

Ported from analyze_blind_dsv11.py; the estimators are imported from the
ds-v10 analyzer so the statistics are literally the same code. Differences,
because the DESIGN differs:

  * TWO primary families: P56 = dsv9 vs G0 (3 seeds pooled, one-sided,
    confirmatory) and P57 = c200pv vs G0 (same form); their two one-sided
    p-values form a BH family with q = 0.05.
  * P58 = head-to-head HDDO-comb-s42 (ref) vs HDDO-dsv9-s42 (arm),
    TWO-SIDED -- no direction was registered.
  * P59 audits: order drift WITHIN each family's block range (1-3 / 4-6),
    repeat self-consistency (5 per primary contrast), side bias.
  * Human-vs-function agreement and window strata per family (descriptive;
    the function side is the registered secondary and never gates).

Hold rule (registered): a CI that straddles 0.5 -> UNRESOLVED, never evidence
of absence, never argued from the point estimate.

Run:
  python \
    scripts/analyze_blind_dsv12.py \
    --export <responses.jsonl>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
import os
from pathlib import Path

from scipy.stats import binomtest, chi2

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "evaluate"))
from blind_rater_fine_tuned import (  # noqa: E402  -- same estimators, deliberately shared
    bh,
    cluster_boot_ci,
    func_verdict,
    mcnemar,
    one_sided_p,
    wilson,
)

DEFAULT_BLIND = Path(os.environ.get("CRYSTALPREF_DATA", "data")) / "blind_maps/ds-v12_labelset-blind-g0_2026-08"
FAMS = {
    "dsv9": [("G0-s42", "HDDO-dsv9-s42"), ("G0-s43", "HDDO-dsv9-s43"), ("G0-s44", "HDDO-dsv9-s44")],
    "c200pv": [("G0-s42", "HDDO-c200pv-s42"), ("G0-s43", "HDDO-c200pv-s43"),
               ("G0-s44", "HDDO-c200pv-s44")],
}
H2H = ("HDDO-comb-s42", "HDDO-dsv9-s42")
N_EXPECT = {"dsv9": 329, "c200pv": 297, "h2h": 114, "repeat": 30}


def two_sided_p(k: int, n: int) -> float:
    return float(binomtest(k, n, 0.5, alternative="two-sided").pvalue) if n else float("nan")


def verdict_label(ci: list[float]) -> str:
    if ci[0] > 0.5:
        return "SIGNIFICANT (arm > ref)"
    if ci[1] < 0.5:
        return "SIGNIFICANT (ref > arm)"
    return "UNRESOLVED"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--blind_dir", type=Path, default=DEFAULT_BLIND)
    ap.add_argument("--rater", required=True)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "2026-08-31_labelset_blind")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    smap = {r["structure_id"]: r for r in csv.DictReader(open(args.blind_dir / "structures_map.csv"))}
    pmap = {r["pair_id"]: r for r in csv.DictReader(open(args.blind_dir / "pairs_map.csv"))}
    rows = [json.loads(l) for l in open(args.export) if l.strip()]
    rows = [r for r in rows if r["rater_id"] == args.rater]
    assert len(pmap) == sum(N_EXPECT.values()) == 770, len(pmap)
    assert len(rows) == 770 and len({r["pair_id"] for r in rows}) == 770

    dec = {}
    for r in rows:
        pm = pmap[r["pair_id"]]
        ref, arm = pm["contrast"].split("_vs_")
        sid_arm = pm["structure_id_a"] if pm["arm_a"] == arm else pm["structure_id_b"]
        sid_ref = pm["structure_id_b"] if pm["arm_a"] == arm else pm["structure_id_a"]
        human = "tie"
        if r["choice"] in ("A", "B"):
            assert r["winner"] in (sid_arm, sid_ref)
            human = "arm" if r["winner"] == sid_arm else "G0"   # "G0" = the reference side
        ext, cur = func_verdict(smap[sid_arm], smap[sid_ref])
        wa, wr_ = smap[sid_arm], smap[sid_ref]
        stratum = ("both_in" if wa["in_window_w0.2"] == "True" and wr_["in_window_w0.2"] == "True"
                   else "neither" if wa["in_window_w0.2"] != "True" and wr_["in_window_w0.2"] != "True"
                   else "one_in")
        fam = ("h2h" if (ref, arm) == H2H
               else "dsv9" if "dsv9" in arm else "c200pv")
        dec[r["pair_id"]] = {
            "pair_id": r["pair_id"], "contrast": pm["contrast"], "family": fam,
            "ref": ref, "arm": arm, "seed": arm.rsplit("-", 1)[-1], "index": pm["index"],
            "block": int(pm["block_id"]), "is_repeat": pm["is_repeat"] == "True",
            "original_pair_id": pm["original_pair_id"],
            "human": human, "confidence": r.get("confidence"),
            "left_vote": (r["winner"] == r["presented_left"]) if human != "tie" else None,
            "func_ext": ext, "func_cur": cur, "window_stratum": stratum,
            "W02_arm": wa["W_w0.2"], "W02_ref": wr_["W_w0.2"], "timestamp": r.get("timestamp", ""),
        }

    orig = [d for d in dec.values() if not d["is_repeat"]]
    reps = [d for d in dec.values() if d["is_repeat"]]
    by_fam = {f: [d for d in orig if d["family"] == f] for f in ("dsv9", "c200pv", "h2h")}
    for f in ("dsv9", "c200pv", "h2h"):
        assert len(by_fam[f]) == N_EXPECT[f], (f, len(by_fam[f]))
    assert len(reps) == N_EXPECT["repeat"]
    R: dict = {"rater": args.rater,
               "n": {f: len(v) for f, v in by_fam.items()} | {"repeat": len(reps)}}

    def wr_block(sub, key="human", two_sided=False):
        dv = [d for d in sub if d[key] in ("arm", "G0")]
        k = sum(1 for d in dv if d[key] == "arm")
        p, lo, hi = wilson(k, len(dv))
        out = {"n_all": len(sub), "n_decisive": len(dv), "wins": k, "wr": p, "ci": [lo, hi],
               "ties": len(sub) - len(dv)}
        out["p_two_sided" if two_sided else "p_one_sided"] = (
            two_sided_p(k, len(dv)) if two_sided else one_sided_p(k, len(dv)))
        out["verdict"] = verdict_label([lo, hi])
        return out

    # ================================================================ P59 first
    print("\n===== P59 -- audits (read BEFORE any win rate) =====")
    by_block = {m: wr_block([d for d in orig if d["block"] == m])
                for m in sorted({d["block"] for d in orig})}
    R["P59_wr_by_block"] = by_block
    for m, v in by_block.items():
        print(f"  block {m}: WR {v['wr']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}]  "
              f"decisive {v['n_decisive']}/{v['n_all']} (ties {v['ties']})")
    R["P59_order_drift"] = {}
    for fam, blocks in (("dsv9", (1, 2, 3)), ("c200pv", (4, 5, 6))):
        cnt = [(by_block[b]["wins"], by_block[b]["n_decisive"]) for b in blocks]
        tot_w, tot_n = sum(w for w, _ in cnt), sum(n for _, n in cnt)
        p0 = tot_w / tot_n if tot_n else float("nan")
        stat = sum((w / n - p0) ** 2 / (p0 * (1 - p0) / n) for w, n in cnt if n)
        pval = float(chi2.sf(stat, len(blocks) - 1))
        R["P59_order_drift"][fam] = {"chi2": stat, "df": len(blocks) - 1, "p": pval,
                                     "reading": "flat" if pval >= 0.05 else "drifting"}
        print(f"  order drift {fam} blocks {blocks}: chi2 {stat:.2f} p {pval:.3f} -> "
              f"{R['P59_order_drift'][fam]['reading'].upper()}")
    agree = both_dec = 0
    trans: Counter = Counter()
    for d in reps:
        o = dec.get(d["original_pair_id"])
        if o is None:
            continue
        trans[(o["human"] == "tie", d["human"] == "tie")] += 1
        if o["human"] != "tie" and d["human"] != "tie":
            both_dec += 1
            agree += o["human"] == d["human"]
    R["P59_repeats"] = {"n": len(reps), "both_decisive": both_dec, "agree": agree,
                        "self_consistency": agree / both_dec if both_dec else float("nan"),
                        "tie_transitions(orig_tie,rep_tie)": {str(k): v for k, v in trans.items()}}
    print(f"  repeats: self-consistency {agree}/{both_dec} = "
          f"{R['P59_repeats']['self_consistency']:.2f}; tie transitions {dict(trans)}")
    lv = [d["left_vote"] for d in dec.values() if d["left_vote"] is not None]
    p, lo, hi = wilson(sum(lv), len(lv))
    R["P59_side_bias_left_vote"] = {"n": len(lv), "rate": p, "ci": [lo, hi]}
    print(f"  side bias: P(vote=left) {p:.3f} [{lo:.3f},{hi:.3f}] n={len(lv)}")

    # ================================================================ P56 / P57
    pvals = {}
    for pn, fam in (("P56", "dsv9"), ("P57", "c200pv")):
        sub = by_fam[fam]
        pooled = wr_block(sub)
        lo_b, hi_b = cluster_boot_ci([(f"{d['seed']}:{d['index']}", 1 if d["human"] == "arm" else 0)
                                      for d in sub if d["human"] != "tie"])
        pooled["ci_cluster_boot"] = [lo_b, hi_b]
        pooled["wr_ties_as_half"] = (pooled["wins"] + 0.5 * pooled["ties"]) / pooled["n_all"]
        per_seed = {s: wr_block([d for d in sub if d["seed"] == s]) for s in ("s42", "s43", "s44")}
        het = sum((v["wr"] - pooled["wr"]) ** 2 / (pooled["wr"] * (1 - pooled["wr"]) / v["n_decisive"])
                  for v in per_seed.values() if v["n_decisive"])
        R[f"{pn}_pooled"] = pooled
        R[f"{pn}_per_seed"] = per_seed
        R[f"{pn}_heterogeneity"] = {"chi2": het, "df": 2, "p": float(chi2.sf(het, 2))}
        pvals[pn] = pooled["p_one_sided"]
        print(f"\n===== {pn} ({fam} vs G0, 3 seeds pooled) =====")
        print(f"  POOLED WR {pooled['wr']:.3f} Wilson [{pooled['ci'][0]:.3f},{pooled['ci'][1]:.3f}] "
              f"cluster-boot [{lo_b:.3f},{hi_b:.3f}] wins {pooled['wins']}/{pooled['n_decisive']} "
              f"(ties {pooled['ties']}) p1={pooled['p_one_sided']:.4f} -> {pooled['verdict']}")
        print(f"  (ties-as-half {pooled['wr_ties_as_half']:.3f} over {pooled['n_all']})")
        for s, v in per_seed.items():
            print(f"  seed {s}: WR {v['wr']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] "
                  f"decisive {v['n_decisive']} (ties {v['ties']})")
        print(f"  heterogeneity chi2 {het:.2f} (df 2), p {R[f'{pn}_heterogeneity']['p']:.3f}")
    rej = bh(pvals, q=0.05)
    R["BH_family"] = {"pvals": pvals, "rejected_q05": rej}
    print(f"\n  BH family (q=0.05): {rej}")

    # ================================================================ P58
    print("\n===== P58 (head-to-head comb-s42 vs dsv9-s42, TWO-SIDED) =====")
    v = wr_block(by_fam["h2h"], two_sided=True)
    R["P58_head_to_head"] = v
    print(f"  WR(dsv9 side) {v['wr']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] "
          f"wins {v['wins']}/{v['n_decisive']} (ties {v['ties']}) p2={v['p_two_sided']:.4f} "
          f"-> {v['verdict']}")

    # ================================================================ human vs function
    print("\n===== human vs function (extended, w0.2; descriptive -- never a gate) =====")
    hf = {}
    for name, sub in (("dsv9", by_fam["dsv9"]), ("c200pv", by_fam["c200pv"]), ("h2h", by_fam["h2h"])):
        both = [d for d in sub if d["human"] != "tie" and d["func_ext"] != "tie"]
        agr = sum(1 for d in both if d["human"] == d["func_ext"])
        b = sum(1 for d in both if d["human"] == "arm" and d["func_ext"] == "G0")
        c = sum(1 for d in both if d["human"] == "G0" and d["func_ext"] == "arm")
        hf[name] = {"n": len(both), "agreement": agr / len(both) if both else float("nan"),
                    "discordant_b_c": [b, c], "mcnemar_p": mcnemar(b, c),
                    "human_wr": wr_block(sub)["wr"], "func_ext_wr": wr_block(sub, "func_ext")["wr"]}
        print(f"  {name:<7} n={len(both):>3} agree {hf[name]['agreement']:.3f} "
              f"discordant {b} vs {c} McNemar p {hf[name]['mcnemar_p']:.3f} | "
              f"human {hf[name]['human_wr']:.3f} vs func-ext {hf[name]['func_ext_wr']:.3f}")
    R["human_vs_function"] = hf
    strata = {}
    for fam in ("dsv9", "c200pv"):
        strata[fam] = {}
        for st in ("both_in", "one_in", "neither"):
            sub = [d for d in by_fam[fam] if d["window_stratum"] == st]
            blk = wr_block(sub)
            strata[fam][st] = {"n": blk["n_all"], "ties": blk["ties"],
                               "tie_rate": blk["ties"] / blk["n_all"] if blk["n_all"] else None,
                               "human_wr": blk["wr"], "ci": blk["ci"]}
        print(f"  strata {fam}: " + "  ".join(
            f"{st} n={strata[fam][st]['n']} tie {strata[fam][st]['tie_rate']:.2f}"
            for st in ("both_in", "one_in", "neither")))
    R["window_strata"] = strata
    conf = {}
    for cval in (1, 2, 3):
        sub = [d for d in orig if d["family"] != "h2h" and d["human"] != "tie"
               and d["func_ext"] != "tie" and d["confidence"] == cval]
        conf[cval] = {"n": len(sub),
                      "agreement": (sum(d["human"] == d["func_ext"] for d in sub) / len(sub)
                                    if sub else None)}
    R["agreement_by_confidence"] = conf
    R["tie_rate"] = {f: wr_block(by_fam[f])["ties"] / len(by_fam[f]) for f in by_fam}
    print("  tie rates:", {f: round(v, 3) for f, v in R["tie_rate"].items()})
    print("  agreement by confidence:",
          {k: (v["n"], round(v["agreement"], 3) if v["agreement"] else None) for k, v in conf.items()})

    with open(args.out / "decoded_pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(next(iter(dec.values())).keys()))
        w.writeheader()
        w.writerows(dec.values())
    (args.out / "results.json").write_text(json.dumps(R, indent=2, default=str) + "\n")
    print(f"\nwrote {args.out}/decoded_pairs.csv + results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
