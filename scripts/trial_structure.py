#!/usr/bin/env python
"""Matched-baseline trials, trial order, and habituation of the stimulation response.

  /opt/conda/envs/ece/bin/python -s scripts/trial_structure.py

Cagatay's questions (2026-12-06):
  1. Do the two animals' basal sniffing frequencies overlap at all, and can we look only
     at trials where they match?
  2. Is anything different in the first trials compared with the last?
  3. Does the stimulation response habituate?

Measures come from the inhalation onsets, per trial, in two windows of the SAME trial:
the 4 s before the light (0.2-4.2 s) and the 4 s light train (4.2-8.2 s). `trial_idx` is
the chronological presentation number, so it is the order variable; `ons` is indexed by
it (ons[trial_idx - 1]).

TRAP, handled here: selecting trials by their own baseline value biases the within-trial
change, because an extreme baseline regresses toward the animal's mean whatever the light
does. So every matched-selection result is reported next to the identical selection applied
to the 0 Hz trials of the same session, which carries the artifact and no light.

The 4-measure function is copied from pattern_inhibition.py on purpose: that script is the
reference for the published numbers and importing it would re-run its analysis.
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "external" / "Sniff"))
import sniff_tools as st  # noqa: E402

DATA = Path("/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/data")
OUT = Path("/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/pattern")
NFRAMES, SR, EST_LAT = 722, 60, 0.2
BSLN_START, LIGHT_ON = 1, 4 + EST_LAT
LIGHT_WIN, BSLN_WIN = (4.2, 8.2), (0.2, 4.2)
BURST_III, MINRUN, NPERM = 1 / 6, 3, 10000
RNG = np.random.default_rng(20261207)          # a new seed: this is not a replication

SESSIONS = {"inhibition 4-10 Hz":   ["230309_KK045", "230309_KK046"],
            "inhibition 0.25-2 Hz": ["230315_KK045", "230315_KK046"],
            "stimulation 4-10 Hz":  ["230313_KK045", "230313_KK046"],
            "stimulation + odour":  ["230316_KK045", "230316_KK046"]}


def measures(onset_row, win):
    """rate, median III, CV of III, burst fraction, bursts/s in one window of one trial."""
    lo, hi = int(win[0] * SR), int(win[1] * SR)
    fr = np.flatnonzero(onset_row[lo:hi])
    dur = win[1] - win[0]
    if fr.size < 3:
        return [np.nan] * 5
    iii = np.diff(fr) / SR
    short = iii < BURST_III
    nb, run = 0, 0
    for s in short:
        run = run + 1 if s else 0
        if run == MINRUN:
            nb += 1
    return [fr.size / dur, np.median(iii), iii.std(ddof=1) / iii.mean(), short.mean(), nb / dur]


NAMES = ["rate (inh/s)", "median III (s)", "CV of III", "burst fraction", "bursts/s"]


def perm_mean(d):
    """Two-sided sign-flip test that the mean of the per-trial differences is zero."""
    d = d[~np.isnan(d)]
    if d.size < 3:
        return np.nan, np.nan, d.size
    obs = d.mean()
    null = (RNG.choice([-1.0, 1.0], size=(NPERM, d.size)) * d).mean(axis=1)
    return obs, (np.abs(null) >= abs(obs)).mean(), d.size


def perm_corr(x, y):
    """Two-sided permutation test on Pearson r, labels shuffled."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if x.size < 5:
        return np.nan, np.nan, x.size
    r = np.corrcoef(x, y)[0, 1]
    null = np.array([np.corrcoef(RNG.permutation(x), y)[0, 1] for _ in range(1000)])
    return r, (np.abs(null) >= abs(r)).mean(), x.size


def load(sess):
    """-> {mouse: (order, freq, baseline[5], light[5])} for one session pair."""
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in sess])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, BSLN_START, LIGHT_ON, list(LIGHT_WIN), 0.5,
                           classic_tracker=False)
    out = {}
    for m, d in enumerate(sniffs):
        mouse = re.search(r"KK\d+", str(d["unique_id"])).group(0)
        order = np.atleast_1d(d["trial_idx"]).astype(int)
        freq = np.atleast_1d(d["trial_led_freq"]).astype(float)
        bas = np.array([measures(ons[t - 1, :, m], BSLN_WIN) for t in order])
        lit = np.array([measures(ons[t - 1, :, m], LIGHT_WIN) for t in order])
        out[mouse] = (order, freq, bas, lit)
    return out


rows = []
print("=" * 78)
print("1. DO THE BASAL RATES OVERLAP, AND WHAT HAPPENS IN THE MATCHED TRIALS?")
print("=" * 78)
for label in ("inhibition 4-10 Hz", "inhibition 0.25-2 Hz"):
    per = load(SESSIONS[label])
    (m1, a), (m2, b) = sorted(per.items())
    r1, r2 = a[2][:, 0], b[2][:, 0]
    lo, hi = max(np.nanmin(r1), np.nanmin(r2)), min(np.nanmax(r1), np.nanmax(r2))
    print(f"\n--- {label}")
    print(f"  {m1} basal rate range {np.nanmin(r1):.2f}-{np.nanmax(r1):.2f}, "
          f"{m2} {np.nanmin(r2):.2f}-{np.nanmax(r2):.2f}  ->  overlap {lo:.2f}-{hi:.2f} inh/s")
    # a tighter common band: the middle of the overlap, so both animals contribute trials
    band = (max(np.nanpercentile(r1, 50), np.nanpercentile(r2, 10)),
            min(np.nanpercentile(r1, 95), np.nanpercentile(r2, 60)))
    print(f"  matched band {band[0]:.2f}-{band[1]:.2f} inh/s")
    for mouse, (order, freq, bas, lit) in ((m1, a), (m2, b)):
        sel = (bas[:, 0] >= band[0]) & (bas[:, 0] <= band[1])
        for grp, keep in (("light ON", freq > 0), ("0 Hz", freq == 0)):
            k = sel & keep
            if k.sum() < 3:
                print(f"    {mouse} {grp:8s} matched n={k.sum()} -- too few to test")
                continue
            print(f"    {mouse} {grp:8s} matched n={k.sum():2d}  "
                  f"basal rate {bas[k, 0].mean():.2f}  basal burst frac {bas[k, 3].mean():.3f}")
            for j in (3, 4, 2):
                obs, p, n = perm_mean(lit[k, j] - bas[k, j])
                print(f"        {NAMES[j]:15s} change {obs:+7.3f}  p={p:.4f}"
                      + ("  *" if p < .05 else ""))
                rows.append(["matched " + label, mouse, grp, NAMES[j], round(float(obs), 4),
                             round(float(p), 4), int(n)])

print()
print("=" * 78)
print("2. FIRST HALF vs LAST HALF OF THE SESSION (basal, before any light)")
print("=" * 78)
for label, sess in SESSIONS.items():
    print(f"\n--- {label}")
    for mouse, (order, freq, bas, lit) in sorted(load(sess).items()):
        half = order <= np.median(order)
        for j in (0, 3):
            f, l = bas[half, j], bas[~half, j]
            obs, p, n = perm_mean(np.concatenate([f, -l]))   # not paired; use the shuffle below
            pool = np.concatenate([f, l])
            d = np.nanmean(f) - np.nanmean(l)
            null = np.array([(lambda q: np.nanmean(q[:f.size]) - np.nanmean(q[f.size:]))
                             (RNG.permutation(pool)) for _ in range(NPERM // 5)])
            pp = (np.abs(null) >= abs(d)).mean()
            r, pr, _ = perm_corr(order.astype(float), bas[:, j])
            print(f"  {mouse} {NAMES[j]:15s} first {np.nanmean(f):6.3f}  last {np.nanmean(l):6.3f}"
                  f"  diff {d:+6.3f} p={pp:.3f}   r(order)={r:+.2f} p={pr:.3f}"
                  + ("  *" if pp < .05 or pr < .05 else ""))
            rows.append(["first-vs-last " + label, mouse, "basal", NAMES[j],
                         round(float(d), 4), round(float(pp), 4), int(order.size)])

print()
print("=" * 78)
print("3. DOES THE STIMULATION RESPONSE HABITUATE?")
print("   evoked = light window - that trial's own baseline, against the order in which")
print("   trials of the SAME frequency were presented (frequency is interleaved)")
print("=" * 78)
for label in ("stimulation 4-10 Hz", "stimulation + odour"):
    print(f"\n--- {label}")
    for mouse, (order, freq, bas, lit) in sorted(load(SESSIONS[label]).items()):
        ev = lit[:, 0] - bas[:, 0]
        rank = np.full(order.size, np.nan)
        for f in np.unique(freq):
            k = np.flatnonzero(freq == f)
            rank[k[np.argsort(order[k])]] = np.arange(k.size)      # 0 = first time at this freq
        for f in np.unique(freq):
            k = freq == f
            if k.sum() < 5:
                continue
            r, p, n = perm_corr(rank[k], ev[k])
            first, last = ev[k & (rank <= 1)], ev[k & (rank >= rank[k].max() - 1)]
            print(f"  {mouse} {f:5.2f} Hz n={k.sum():2d}  evoked {np.nanmean(ev[k]):+5.2f} inh/s"
                  f"   first two {np.nanmean(first):+5.2f}  last two {np.nanmean(last):+5.2f}"
                  f"   r(order)={r:+.2f} p={p:.3f}" + ("  *" if p < .05 else ""))
            rows.append(["habituation " + label, mouse, f"{f:g} Hz", "evoked rate (inh/s)",
                         round(float(r), 4), round(float(p), 4), int(n)])
        # The baseline falls across a session (section 2) and the driven rate saturates,
        # so a DIFFERENCE measure grows with time even if nothing about the response changes.
        # The absolute rate reached under the light is the measure that cannot do that.
        for f in np.unique(freq):
            k = (freq == f) & (freq > 0)
            if k.sum() < 5:
                continue
            ra, pa, _ = perm_corr(rank[k], lit[k, 0])
            rb, pb, _ = perm_corr(rank[k], bas[k, 0])
            print(f"      {f:5.2f} Hz  absolute rate under light {np.nanmean(lit[k, 0]):5.2f} "
                  f"r(order)={ra:+.2f} p={pa:.3f}   its baseline r(order)={rb:+.2f} p={pb:.3f}")
            rows.append(["habituation-absolute " + label, mouse, f"{f:g} Hz",
                         "rate under light (inh/s)", round(float(ra), 4), round(float(pa), 4),
                         int(k.sum())])
        # pooled across frequencies, order within frequency
        r, p, n = perm_corr(rank, ev)
        print(f"  {mouse} pooled across frequencies   r(order within freq)={r:+.2f} p={p:.3f}"
              + ("  *" if p < .05 else ""))
        rows.append(["habituation " + label, mouse, "pooled", "evoked rate (inh/s)",
                     round(float(r), 4), round(float(p), 4), int(n)])

import csv
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "trial_structure.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["analysis", "mouse", "group", "measure", "statistic", "p_perm", "n"])
    w.writerows(rows)
print(f"\nwrote {OUT / 'trial_structure.csv'}")
