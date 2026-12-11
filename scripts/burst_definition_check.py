#!/usr/bin/env python
"""Does the bout result depend on how a bout is defined?

  /opt/conda/envs/ece/bin/python -s scripts/burst_definition_check.py

Three definitions, run side by side on the same trials:

  absolute   sniff-clamp's: a cycle is fast when it is shorter than 1/6 s, and a bout
             is >= 3 consecutive fast cycles. Pinned to the 6 inhalations/s ceiling
             reported for exploratory sniffing in mice (Wesson et al. 2008,
             Chem Senses 33:581-596).
  published  Kondrakiewicz et al. 2025 (bioRxiv 10.64898/2025.12.05.692548), the same
             lab and the same animals: "A bout was defined as a sequence of at least 6
             consecutive inhalations with all inter-inhalation intervals shorter than
             1/3.5 s (instantaneous rate > 3.5 Hz)". A looser rate over a longer run.
  relative   a trial-adaptive rule: a cycle is fast when its duration falls below the
             60th percentile OF THAT TRIAL's own cycle durations, bout >= 3 consecutive
             fast cycles. It follows the animal rather than a fixed rate.

A result that holds under all three does not rest on the threshold.

PORTING CHOICE, stated because it is the only real decision here: the percentile is taken
over the WHOLE trial (baseline window and light window together), not within each window.
A within-window percentile would make 40 % of each window's cycles fast by construction
and the comparison inert.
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
FAST_PCT, MIN_BOUT = 60.0, 3          # trial-relative rule
ABS_III = 1 / 6                       # sniff-clamp's absolute rule
PUB_III, PUB_MIN = 1 / 3.5, 6         # Kondrakiewicz et al. 2025, verbatim
NPERM = 10000
RNG = np.random.default_rng(20261208)

SESSIONS = {"inhibition 0.25-2 Hz":  ["230315_KK045", "230315_KK046"],
            "inhibition 4-10 Hz":    ["230309_KK045", "230309_KK046"],
            "stimulation (control)": ["230313_KK045", "230313_KK046"]}


def runs_at_least(flag, n):
    """Mark every element inside a run of >= n consecutive True."""
    out = np.zeros(len(flag), bool)
    run = 0
    for i, x in enumerate(flag):
        run = run + 1 if x else 0
        if run >= n:
            out[i - run + 1:i + 1] = True
    return out


def occupancy(onset_row):
    """Bout occupancy in the baseline and light window, under both definitions.

    Returns the fraction of that window's cycles sitting inside a bout, as
    (rel_bsln, rel_light, abs_bsln, abs_light, pub_bsln, pub_light).
    """
    lo, hi = int(BSLN_WIN[0] * SR), int(LIGHT_WIN[1] * SR)
    fr = np.flatnonzero(onset_row[lo:hi]) + lo          # frames, whole trial
    if fr.size < 8:
        return [np.nan] * 6
    dur = np.diff(fr) / SR                              # cycle durations, whole trial
    start = fr[:-1]                                     # each cycle labelled by its start
    thr = np.percentile(dur, FAST_PCT)                  # ONE threshold for the trial
    in_rel = runs_at_least(dur < thr, MIN_BOUT)
    in_abs = runs_at_least(dur < ABS_III, MIN_BOUT)
    in_pub = runs_at_least(dur < PUB_III, PUB_MIN)
    edge = int(LIGHT_WIN[0] * SR)
    b, l = start < edge, start >= edge
    if b.sum() < 3 or l.sum() < 3:
        return [np.nan] * 6
    return [in_rel[b].mean(), in_rel[l].mean(), in_abs[b].mean(), in_abs[l].mean(),
            in_pub[b].mean(), in_pub[l].mean()]


def paired_perm(d):
    d = d[~np.isnan(d)]
    if d.size < 3:
        return np.nan, np.nan, d.size
    obs = d.mean()
    null = (RNG.choice([-1.0, 1.0], size=(NPERM, d.size)) * d).mean(axis=1)
    return obs, (np.abs(null) >= abs(obs)).mean(), d.size


rows = []
print("bout occupancy = fraction of a window's cycles that sit inside a bout")
print("absolute  = sniff-clamp: >= 3 cycles shorter than 1/6 s")
print("published = Kondrakiewicz et al. 2025: >= 6 cycles shorter than 1/3.5 s")
print("relative  = trial-adaptive: >= 3 cycles below the trial's 60th percentile\n")
for label, sess in SESSIONS.items():
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in sess])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, BSLN_START, LIGHT_ON, list(LIGHT_WIN), 0.5,
                           classic_tracker=False)
    print(f"=== {label}")
    for m, d in enumerate(sniffs):
        mouse = re.search(r"KK\d+", str(d["unique_id"])).group(0)
        freq = np.atleast_1d(d["trial_led_freq"]).astype(float)
        idx = np.atleast_1d(d["trial_idx"]).astype(int)
        for grp, keep in (("light ON", freq > 0), ("0 Hz", freq == 0)):
            tr = idx[keep]
            if tr.size == 0:
                continue
            v = np.array([occupancy(ons[t - 1, :, m]) for t in tr])
            line = f"  {mouse} {grp:8s} n={tr.size:2d}"
            for nm, (bi, li) in (("relative", (0, 1)), ("absolute", (2, 3)), ("published", (4, 5))):
                obs, p, n = paired_perm(v[:, li] - v[:, bi])
                line += (f" | {nm}: baseline {np.nanmean(v[:, bi]):.3f} -> light "
                         f"{np.nanmean(v[:, li]):.3f}  change {obs:+.3f} p={p:.4f}"
                         + ("*" if p < .05 else " "))
                rows.append([label, mouse, grp, nm, round(float(np.nanmean(v[:, bi])), 4),
                             round(float(obs), 4), round(float(p), 4), int(n)])
            print(line)
    print()

import csv
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "burst_definition_check.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["session", "mouse", "group", "definition", "baseline_occupancy",
                "change_vs_own_baseline", "p_paired_perm", "n_trials"])
    w.writerows(rows)
print(f"wrote {OUT / 'burst_definition_check.csv'}")
