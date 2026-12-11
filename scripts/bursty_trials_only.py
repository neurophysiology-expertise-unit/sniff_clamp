#!/usr/bin/env python
"""Restrict to trials that actually burst, and ask both animals the same question.

  /opt/conda/envs/ece/bin/python -s scripts/bursty_trials_only.py

Cagatay (2026-12-09): does mouse 1 have bursty trials at all, and if we compare only
bursty trials in BOTH animals, does the inhibition effect appear in both?

A trial is BURSTY when its pre-light window already contains a bout. Two definitions:
  relative  trial-adaptive: a cycle is fast below the 60th percentile of THAT TRIAL's own
            cycle durations (threshold taken over the whole trial, baseline + light);
            a bout is >= 3 consecutive fast cycles.
  absolute  sniff-clamp's: a cycle shorter than 1/6 s; a bout is >= 3 consecutive.

TRAP: selecting trials by their own baseline biases the within-trial change, because an
extreme baseline regresses toward the animal's mean whatever the light does. The 0 Hz
trials get the identical selection and carry that bias with no light, so they are the
reference for every number here.
"""
import re
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "external" / "Sniff"))
import sniff_tools as st  # noqa: E402

DATA = Path(os.environ.get("SNIFF_CLAMP_DATA",
                           "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/data"))
OUT = Path(os.environ.get("SNIFF_CLAMP_OUT",
                          "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/pattern"))
NFRAMES, SR, EST_LAT = 722, 60, 0.2
BSLN_START, LIGHT_ON = 1, 4 + EST_LAT
LIGHT_WIN, BSLN_WIN = (4.2, 8.2), (0.2, 4.2)
FAST_PCT, MIN_BOUT, ABS_III = 60.0, 3, 1 / 6
NPERM = 10000
RNG = np.random.default_rng(20261209)

SESSIONS = {"inhibition 0.25-2 Hz":  ["230315_KK045", "230315_KK046"],
            "inhibition 4-10 Hz":    ["230309_KK045", "230309_KK046"],
            "stimulation (control)": ["230313_KK045", "230313_KK046"]}


def runs_at_least(flag, n):
    out = np.zeros(len(flag), bool)
    run = 0
    for i, x in enumerate(flag):
        run = run + 1 if x else 0
        if run >= n:
            out[i - run + 1:i + 1] = True
    return out


def trial_bouts(onset_row):
    """Bout occupancy in each window, under each definition, plus the cycle counts."""
    lo, hi = int(BSLN_WIN[0] * SR), int(LIGHT_WIN[1] * SR)
    fr = np.flatnonzero(onset_row[lo:hi]) + lo
    if fr.size < 8:
        return None
    dur, start = np.diff(fr) / SR, fr[:-1]
    edge = int(LIGHT_WIN[0] * SR)
    b, l = start < edge, start >= edge
    if b.sum() < 3 or l.sum() < 3:
        return None
    out = {}
    for nm, fast in (("relative", dur < np.percentile(dur, FAST_PCT)),
                     ("absolute", dur < ABS_III)):
        inb = runs_at_least(fast, MIN_BOUT)
        out[nm] = (inb[b].mean(), inb[l].mean())
    return out


def paired_perm(d):
    d = np.asarray(d)[~np.isnan(d)]
    if d.size < 3:
        return np.nan, np.nan, d.size
    obs = d.mean()
    null = (RNG.choice([-1.0, 1.0], size=(NPERM, d.size)) * d).mean(axis=1)
    return obs, (np.abs(null) >= abs(obs)).mean(), d.size


rows = []
for label, sess in SESSIONS.items():
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in sess])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, BSLN_START, LIGHT_ON, list(LIGHT_WIN), 0.5,
                           classic_tracker=False)
    print(f"\n=== {label}")
    for m, d in enumerate(sniffs):
        mouse = re.search(r"KK\d+", str(d["unique_id"])).group(0)
        freq = np.atleast_1d(d["trial_led_freq"]).astype(float)
        idx = np.atleast_1d(d["trial_idx"]).astype(int)
        for defn in ("relative", "absolute"):
            for grp, keep in (("light ON", freq > 0), ("0 Hz", freq == 0)):
                tr = idx[keep]
                vals = [(t, trial_bouts(ons[t - 1, :, m])) for t in tr]
                vals = [(t, v[defn]) for t, v in vals if v is not None]
                bursty = [(t, bl, li) for t, (bl, li) in vals if bl > 0]
                n_all, n_b = len(vals), len(bursty)
                if n_b == 0:
                    print(f"  {mouse} {defn:8s} {grp:8s} bursty trials 0 / {n_all}"
                          "   -- nothing to test")
                    rows.append([label, mouse, defn, grp, 0, n_all, "", "", ""])
                    continue
                bl = np.array([b for _, b, _ in bursty])
                li = np.array([l for _, _, l in bursty])
                obs, p, n = paired_perm(li - bl)
                print(f"  {mouse} {defn:8s} {grp:8s} bursty trials {n_b:2d} / {n_all:2d}"
                      f"   occupancy {bl.mean():.3f} -> {li.mean():.3f}"
                      f"   change {obs:+.3f}  p={p:.4f}" + ("  *" if p < .05 else ""))
                rows.append([label, mouse, defn, grp, n_b, n_all, round(float(bl.mean()), 4),
                             round(float(obs), 4), round(float(p), 4)])

# ---------------------------------------------------------------- second threshold
# Selecting by a trial's own burstiness biases the change. Trial POSITION does not: it
# is fixed before the data exist. If bursting habituates over a session, the early
# trials are the bursty ones, and position becomes an unbiased way to pick them.
print("\n" + "=" * 78)
print("SECOND THRESHOLD: trial position, which cannot be biased by the measured value")
print("early = first half of the session by trial_idx, late = second half")
print("=" * 78)
for label, sess in SESSIONS.items():
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in sess])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, BSLN_START, LIGHT_ON, list(LIGHT_WIN), 0.5,
                           classic_tracker=False)
    print(f"\n=== {label}")
    for m, d in enumerate(sniffs):
        mouse = re.search(r"KK\d+", str(d["unique_id"])).group(0)
        freq = np.atleast_1d(d["trial_led_freq"]).astype(float)
        idx = np.atleast_1d(d["trial_idx"]).astype(int)
        med = np.median(idx)
        for defn in ("relative", "absolute"):
            for grp, keep in (("light ON", freq > 0), ("0 Hz", freq == 0)):
                for half, sel in (("early", idx <= med), ("late", idx > med)):
                    tr = idx[keep & sel]
                    v = [trial_bouts(ons[t - 1, :, m]) for t in tr]
                    v = [x[defn] for x in v if x is not None]
                    if len(v) < 3:
                        continue
                    bl = np.array([a for a, _ in v]); li = np.array([b for _, b in v])
                    obs, pp, n = paired_perm(li - bl)
                    print(f"  {mouse} {defn:8s} {grp:8s} {half:5s} n={n:2d}  "
                          f"baseline occupancy {bl.mean():.3f}  change {obs:+.3f} p={pp:.4f}"
                          + ("  *" if pp < .05 else ""))
                    rows.append([label + " / " + half, mouse, defn, grp, n, n,
                                 round(float(bl.mean()), 4), round(float(obs), 4),
                                 round(float(pp), 4)])

import csv
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "bursty_trials_only.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["session", "mouse", "definition", "group", "n_bursty", "n_trials",
                "baseline_occupancy", "change_vs_own_baseline", "p_paired_perm"])
    w.writerows(rows)
print(f"\nwrote {OUT / 'bursty_trials_only.csv'}")
