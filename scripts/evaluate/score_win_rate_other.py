#!/usr/bin/env python3
"""H-DDO external WR vs G0 (one-time, 2026-08-25) -- runs the frozen registration on the scoring
share under $CRYSTALPREF_DATA/scores/.

What it does (no statistics of its own -- everything is delegated to the calibrated
scripts/paired_wr.py):
  1. merges ro_W_hamgnn.csv (5 arms) with g0_s42_reused_from_j2.csv (arm G0 -> group G0-s42);
  2. adds pooled groups HDDO-pool / G0-pool with index = seed_offset + index
     (s42 +0, s43 +1000, s44 +2000) so the paired estimator can pool 3 seeds;
  3. mirrors results/2026-08-25_hddo_external_wr/volume_flags.csv (vpa > 100, computed
     from the CIFs with the method validated 0-mismatch vs the flags on 2026-08-22)
     onto the pooled groups;
  4. runs paired_wr.py with --primary w0.2 (REGISTERED) and w0.5 / w1.0 (descriptive).
Outputs: results/2026-08-25_hddo_external_wr/{merged_scores.csv,volume_flags_merged.csv,
         paired_wr_w0.2.json,paired_wr_w0.5.json,paired_wr_w1.0.json}
Run:  PYTHONNOUSERSITE=1 python scripts/run_hddo_wr.py
"""
import argparse, csv, os, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("CRYSTALPREF_DATA", "data"))
SHARE = DATA / "scores/hddo_flatband_W_20260825"
OUT = REPO / "results/2026-08-25_hddo_external_wr"
_ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_ap.add_argument("--share", type=Path, default=SHARE)
_ap.add_argument("--out", type=Path, default=OUT)
_a = _ap.parse_args()
SHARE, OUT = _a.share, _a.out
OFF = {"s42": 0, "s43": 1000, "s44": 2000}
FIELDS = ["group", "index", "cif", "W_w1.0", "W_w0.5", "W_w0.2", "in_window_w1.0",
          "in_window_w0.5", "in_window_w0.2", "ef_ref", "ef_corrected", "status", "fail_reason"]

rows = []
for r in csv.DictReader(open(SHARE / "ro_W_hamgnn.csv")):
    rows.append({k: r[k] for k in FIELDS})
for r in csv.DictReader(open(SHARE / "g0_s42_reused_from_j2.csv")):
    assert r["arm"] == "G0"
    d = {k: r[k] for k in FIELDS if k != "group"}; d["group"] = "G0-s42"; rows.append(d)
pooled = []
for r in rows:
    fam, seed = r["group"].split("-")
    d = dict(r); d["group"] = f"{fam}-pool"; d["index"] = str(OFF[seed] + int(r["index"])); pooled.append(d)
with open(OUT / "merged_scores.csv", "w", newline="") as f:
    w = csv.DictWriter(f, FIELDS, lineterminator="\n"); w.writeheader(); w.writerows(rows + pooled)

flags = list(csv.DictReader(open(OUT / "volume_flags.csv")))
with open(OUT / "volume_flags_merged.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["group", "index", "flagged"])
    for r in flags:
        fam, seed = r["group"].split("-")
        w.writerow([r["group"], r["index"], r["flagged"]])
        w.writerow([f"{fam}-pool", OFF[seed] + int(r["index"]), r["flagged"]])

contrasts = [f"HDDO-{s}:G0-{s}" for s in ("s42", "s43", "s44")] + ["HDDO-pool:G0-pool"]
for prim in ("w0.2", "w0.5", "w1.0"):
    cmd = [sys.executable, str(REPO / "scripts/evaluate/paired_win_rate.py"),
           "--scores", str(OUT / "merged_scores.csv"), "--volume_flags", str(OUT / "volume_flags_merged.csv"),
           "--primary", prim, "--out", str(OUT / f"paired_wr_{prim}.json")]
    for c in contrasts:
        cmd += ["--contrast", c]
    print(f"\n===== primary {prim} {'(REGISTERED)' if prim == 'w0.2' else '(descriptive)'} =====")
    subprocess.run(cmd, check=True)
