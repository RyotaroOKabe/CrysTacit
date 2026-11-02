"""Paired external win rate that uses every scored structure (2026-08-17).

Why this exists
---------------
The incumbent convention adopts a pair only when BOTH arms are ``in_window`` at
the chosen window. At w0.2 -- the window locked in par.4b -- that discards more
than half of the generated structures: on the hb4 batch, 111 commonly-scored
indices collapse to ~45 adopted pairs.

⚠️ What is discarded is NOT missing data. ``in_window=False`` means
``W_in_window`` returned inf, i.e. no band near E_F stays inside the window over
``min_coverage`` of the k-path (the ``score_v2.py``). That is the WORST possible
flatness outcome and it is perfectly ordered against any finite W. Dropping it
throws away power AND conditions on a post-treatment variable, which can bias
the estimate either way.

So this module scores two estimators side by side:

``current``   both-in-window only. Reproduces the incumbent numbers; kept so the
              new estimator can be calibrated against the registered values.
``extended``  every commonly-scored index is used. inf loses to any finite W;
              when both arms are inf at the primary window the comparison falls
              back to the next wider window, which resolves nearly every tie
              (hb4: 0-1 ties left out of ~111).

The primary window stays w0.2 (locked par.4b: the W_v2 label is a +-0.2 eV
quantity, so training and evaluation must not use different windows). The wider
windows enter only as a tie-break, never to overturn a w0.2 decision.

A second outcome is reported that the paired-W test structurally cannot see:
the in-window RATE itself (McNemar). If a generator turns structures that had no
flat band into structures that do, the both-in-window rule deletes exactly those
cases.

Usage:
    PYTHONNOUSERSITE=1 python scripts/paired_wr.py \
        --scores SK_ro_W_hamgnn.csv --scores OTHER_BATCH.csv \
        --volume_flags volume_flags.csv \
        --contrast HB2-FILT:HB-RAWc --contrast HB4-FILT:G0 \
        --out results/.../paired_wr.json
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

WINDOWS = ("w0.2", "w0.5", "w1.0")     # primary first; the rest are tie-breaks
TIE_EV = 1e-3                          # |dW| below this counts as a tie


def load_scores(paths):
    """the per-structure CSV -> {arm: {index: row}}. Column is `group` or `arm`."""
    out = defaultdict(dict)
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                key = "group" if "group" in r else "arm"
                out[r[key]][int(r["index"])] = r
    return out


def load_flags(paths):
    """Volume-flag exclusions. ⚠️ The column is `flagged` in the hb4 delivery and
    `volume_flag` elsewhere; guessing one name silently loaded ZERO flags once, so
    accept either and fail loudly if neither is present."""
    flags = set()
    for p in paths or []:
        with open(p) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        col = next((c for c in ("flagged", "volume_flag", "volume_flagged")
                    if c in rows[0]), None)
        if col is None:
            raise SystemExit(f"{p}: no flag column among {list(rows[0])}")
        key = "group" if "group" in rows[0] else "arm"
        for r in rows:
            if str(r[col]).strip().lower() in ("true", "1"):
                flags.add((r[key], int(r["index"])))
    return flags


def _W(row, w):
    """Finite W if the band qualifies at this window, else inf (the worst outcome)."""
    v = float(row[f"W_{w}"])
    return v if row[f"in_window_{w}"] == "True" and not math.isinf(v) else math.inf


def _usable(arm, rows, i, flags):
    return (i in rows and rows[i]["status"] == "OK" and (arm, i) not in flags)


def _summary(wins, losses, ties):
    n = wins + losses + ties
    if n == 0:
        return {"n": 0}
    p = (wins + 0.5 * ties) / n
    se = math.sqrt(p * (1 - p) / n)
    # one-sided sign test on discordant pairs (ties carry no directional info)
    d = wins + losses
    tail = sum(math.comb(d, k) for k in range(wins, d + 1)) / 2 ** d if d else 1.0
    return {"n": n, "wins": wins, "losses": losses, "ties": ties, "wr": p,
            "ci95": [max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)],
            "p_sign_one_sided": min(1.0, tail),
            "mde_one_sided_80": 0.5 + (1.645 + 0.842) / (2 * math.sqrt(n))}


def compare(rows_a, rows_b, name_a, name_b, flags, mode, primary="w0.2"):
    """mode='current' (both-in-window only) or 'extended' (inf loses, wider window breaks ties)."""
    order = [primary] + [w for w in WINDOWS if w != primary]
    wins = losses = ties = 0
    for i in sorted(set(rows_a) & set(rows_b)):
        if not (_usable(name_a, rows_a, i, flags) and _usable(name_b, rows_b, i, flags)):
            continue
        if mode == "current":
            a, b = _W(rows_a[i], primary), _W(rows_b[i], primary)
            if math.isinf(a) or math.isinf(b):
                continue
            if abs(a - b) <= TIE_EV:
                ties += 1
            elif a < b:
                wins += 1
            else:
                losses += 1
            continue
        verdict = None
        for w in order:
            a, b = _W(rows_a[i], w), _W(rows_b[i], w)
            if math.isinf(a) and math.isinf(b):
                continue                      # undecided here -> try a wider window
            if math.isinf(b):
                verdict = 1; break            # only B failed to hold a band
            if math.isinf(a):
                verdict = 0; break
            if abs(a - b) > TIE_EV:
                verdict = 1 if a < b else 0; break
        if verdict is None:
            ties += 1
        elif verdict:
            wins += 1
        else:
            losses += 1
    return _summary(wins, losses, ties)


def inwindow_mcnemar(rows_a, rows_b, name_a, name_b, flags, w="w0.2"):
    """Did the arm CHANGE whether a flat band exists at all? The paired-W test
    deletes exactly these cases, so it cannot answer this."""
    both = a_only = b_only = neither = 0
    for i in sorted(set(rows_a) & set(rows_b)):
        if not (_usable(name_a, rows_a, i, flags) and _usable(name_b, rows_b, i, flags)):
            continue
        ia = not math.isinf(_W(rows_a[i], w))
        ib = not math.isinf(_W(rows_b[i], w))
        both += ia and ib
        a_only += ia and not ib
        b_only += ib and not ia
        neither += not ia and not ib
    d = a_only + b_only
    p = 1.0
    if d:
        k = min(a_only, b_only)
        p = min(1.0, 2 * sum(math.comb(d, x) for x in range(k + 1)) / 2 ** d)
    return {"window": w, "both": both, "a_only": a_only, "b_only": b_only,
            "neither": neither, "n": both + d + neither, "mcnemar_p_two_sided": p}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", action="append", required=True,
                    help="Per-structure CSV (repeatable; batches are merged)")
    ap.add_argument("--volume_flags", action="append", default=[])
    ap.add_argument("--contrast", action="append", required=True, help="ARM_A:ARM_B")
    ap.add_argument("--primary", default="w0.2",
                    help="primary window (locked par.4b = w0.2); others are tie-breaks")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    scores = load_scores(args.scores)
    flags = load_flags(args.volume_flags)
    print(f"[paired_wr] arms: {', '.join(sorted(scores))}  volume-flagged: {len(flags)}")

    report = {"primary_window": args.primary, "tie_ev": TIE_EV,
              "window_order": [args.primary] + [w for w in WINDOWS if w != args.primary],
              "contrasts": {}}
    for spec in args.contrast:
        a, b = spec.split(":", 1)
        if a not in scores or b not in scores:
            print(f"[paired_wr] SKIP {spec}: arm not present")
            continue
        report["contrasts"][spec] = {
            "current": compare(scores[a], scores[b], a, b, flags, "current", args.primary),
            "extended": compare(scores[a], scores[b], a, b, flags, "extended", args.primary),
            "inwindow_mcnemar": inwindow_mcnemar(scores[a], scores[b], a, b, flags, args.primary),
        }
        c, e = report["contrasts"][spec]["current"], report["contrasts"][spec]["extended"]
        m = report["contrasts"][spec]["inwindow_mcnemar"]
        print(f"  {spec:26s} current {c.get('wr', float('nan')):.3f} n={c.get('n', 0):3d}"
              f" | extended {e['wr']:.3f} n={e['n']:3d} "
              f"[{e['ci95'][0]:.2f},{e['ci95'][1]:.2f}] p={e['p_sign_one_sided']:.3f}"
              f" ties={e['ties']} | in-window {m['a_only']}/{m['b_only']} p={m['mcnemar_p_two_sided']:.3f}")

    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(report, indent=1))
    print(f"[paired_wr] -> {op}")


if __name__ == "__main__":
    main()
