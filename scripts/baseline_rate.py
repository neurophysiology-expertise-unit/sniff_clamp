#!/usr/bin/env python
"""Do the two mice differ in BASAL breathing, before any light?

  /opt/conda/envs/ece/bin/python -s scripts/baseline_rate.py

Cagatay's question (2026-12-06): is the basal sniffing frequency different between the
two animals in the inhibition sessions? It matters for the burst result -- only KK046
lost its sniff bursts under 455 nm light, and a mouse that already breathes slowly and
regularly at rest has no bursts to lose.

Every measure is taken in the 4 s BEFORE the light of each trial (0.2-4.2 s), so it is
genuinely light-free, and every trial of the session contributes, light and 0 Hz alike.
The between-animal test is an unpaired two-sided permutation test on trial labels.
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
BSLN_WIN = (0.2, 4.2)            # 4 s, before the light, same trial
BURST_III = 1 / 6
NPERM = 10000
RNG = np.random.default_rng(20261206)

SESSIONS = {"inhibition 4-10 Hz":    ["230309_KK045", "230309_KK046"],
            "inhibition 0.25-2 Hz":  ["230315_KK045", "230315_KK046"],
            "stimulation 4-10 Hz":   ["230313_KK045", "230313_KK046"],
            "stimulation + odour":   ["230316_KK045", "230316_KK046"]}


def basal(onset_row):
    """Rate, typical interval, regularity and burst fraction in the pre-light window."""
    lo, hi = int(BSLN_WIN[0] * SR), int(BSLN_WIN[1] * SR)
    fr = np.flatnonzero(onset_row[lo:hi])
    if fr.size < 3:
        return [np.nan] * 4
    iii = np.diff(fr) / SR
    return [fr.size / (BSLN_WIN[1] - BSLN_WIN[0]), np.median(iii),
            iii.std(ddof=1) / iii.mean(), (iii < BURST_III).mean()]


def unpaired_perm(a, b):
    """Two-sided permutation test on the difference of means, labels shuffled."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if a.size < 3 or b.size < 3:
        return np.nan, np.nan
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    null = np.empty(NPERM)
    for i in range(NPERM):
        p = RNG.permutation(pool)
        null[i] = p[:a.size].mean() - p[a.size:].mean()
    return obs, (np.abs(null) >= abs(obs)).mean()


NAMES = ["rate (inh/s)", "median III (s)", "CV of III", "burst fraction"]
rows = []
for label, sess in SESSIONS.items():
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in sess])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, BSLN_START, LIGHT_ON, [4.2, 8.2], 0.5,
                           classic_tracker=False)
    per = {}
    print(f"\n=== {label} ===")
    for m, d in enumerate(sniffs):
        mouse = re.search(r"KK\d+", str(d["unique_id"])).group(0)
        tr = np.atleast_1d(d["trial_idx"]).astype(int) - 1
        v = np.array([basal(ons[t, :, m]) for t in tr])
        per[mouse] = v
        print(f"  {mouse}  n={tr.size:3d} trials")
        for k, nm in enumerate(NAMES):
            print(f"      {nm:15s} {np.nanmean(v[:, k]):6.3f} +/- {np.nanstd(v[:, k], ddof=1):5.3f}")
    (m1, v1), (m2, v2) = sorted(per.items())
    for k, nm in enumerate(NAMES):
        obs, p = unpaired_perm(v1[:, k], v2[:, k])
        star = "  *" if p < 0.05 else ""
        print(f"  {m1} - {m2}  {nm:15s} {obs:+6.3f}  p={p:.4f}{star}")
        rows.append([label, nm, m1, np.nanmean(v1[:, k]), np.nanstd(v1[:, k], ddof=1), v1.shape[0],
                     m2, np.nanmean(v2[:, k]), np.nanstd(v2[:, k], ddof=1), v2.shape[0], obs, p])

import csv
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "baseline_rate.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["session", "measure", "mouse_a", "mean_a", "sd_a", "n_a",
                "mouse_b", "mean_b", "sd_b", "n_b", "diff_a_minus_b", "p_perm"])
    for r in rows:
        w.writerow(r[:3] + [round(float(x), 4) for x in r[3:5]] + [r[5], r[6]]
                   + [round(float(x), 4) for x in r[7:9]] + [r[9]]
                   + [round(float(x), 4) for x in r[10:]])
print(f"\nwrote {OUT / 'baseline_rate.csv'}")
