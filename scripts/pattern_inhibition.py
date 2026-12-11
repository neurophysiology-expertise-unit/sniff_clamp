#!/usr/bin/env python
"""Does inhibition change the PATTERN of breathing, not its mean rate?

  /opt/conda/envs/ece/bin/python -s scripts/pattern_inhibition.py

Cagatay's observation (2026-12-06): in the inhibition example the inter-inhalation
interval looked SHORTER and the bursts looked GONE during the light. Mean rate in the
light window cannot see either of those: a loss of bursts with shorter typical intervals
can leave the mean untouched.

So measure, per trial, inside the light window and inside the matched no-light baseline
of the same trial:

  median III     median inter-inhalation interval (s)   -- "typical" interval, burst-robust
  CV of III      SD / mean of the intervals             -- regularity; bursting inflates it
  burst fraction fraction of intervals < 1/6 s          -- 6 inh/s is the sniffing ceiling,
                                                           so these are within-burst intervals
  n bursts       runs of >= 3 consecutive intervals < 1/6 s, per second

Every measure is paired within trial (light window vs that trial's own baseline), so
session-to-session drift in resting breathing cannot produce an effect. The test is a
two-sided paired permutation test on the per-trial differences (sign flips), 10,000 draws,
and the no-light (0 Hz) trials of the same session are the control for the window itself.

Nothing here is baseline-subtracted twice: intervals come from raw onset frames.
"""
import re
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "external" / "Sniff"))
import sniff_tools as st  # noqa: E402

DATA = Path(os.environ.get("SNIFF_CLAMP_DATA",
                           "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/data"))
OUT = Path(os.environ.get("SNIFF_CLAMP_OUT",
                          "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/pattern"))
NFRAMES, SR, EST_LAT = 722, 60, 0.2
BSLN_START, LIGHT_ON = 1, 4 + EST_LAT
LIGHT_WIN = (4.2, 8.2)          # the 4 s light train
BSLN_WIN = (0.2, 4.2)           # the matched 4 s before it, same trial
BURST_III = 1 / 6               # an interval shorter than this is inside a sniff burst
MINRUN, NPERM = 3, 10000
RNG = np.random.default_rng(20261206)

SESSIONS = {
    "inhibition 4-10 Hz":   ["230309_KK045", "230309_KK046"],
    "inhibition 0.25-2 Hz": ["230315_KK045", "230315_KK046"],
    "stimulation (control)": ["230313_KK045", "230313_KK046"],
}


def measures(onset_row, win):
    """4 scalars from the inhalation onsets of one trial inside one window."""
    lo, hi = int(win[0] * SR), int(win[1] * SR)
    fr = np.flatnonzero(onset_row[lo:hi])
    if fr.size < 3:
        return [np.nan] * 4
    iii = np.diff(fr) / SR
    short = iii < BURST_III
    # runs of >= MINRUN consecutive short intervals
    nb, run = 0, 0
    for s in short:
        run = run + 1 if s else 0
        if run == MINRUN:
            nb += 1
    return [np.median(iii), iii.std(ddof=1) / iii.mean() if iii.mean() else np.nan,
            short.mean(), nb / (win[1] - win[0])]


def paired_perm(d):
    """Two-sided paired permutation test by sign flips on the per-trial differences."""
    d = d[~np.isnan(d)]
    if d.size < 3:
        return np.nan, np.nan
    obs = d.mean()
    signs = RNG.choice([-1.0, 1.0], size=(NPERM, d.size))
    null = (signs * d).mean(axis=1)
    return obs, (np.abs(null) >= abs(obs)).mean()


NAMES = ["median III (s)", "CV of III", "burst fraction", "bursts/s"]

EXC, INH, CTRL = "#0072B2", "#E69F00", "#999999"   # blue excitation / orange inhibition / grey
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "figure.dpi": 300})

OUT.mkdir(parents=True, exist_ok=True)
rows = []
diffs = {}        # (label, mouse, group) -> per-trial difference array
for label, sess in SESSIONS.items():
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in sess])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, BSLN_START, LIGHT_ON, list(LIGHT_WIN), 0.5,
                           classic_tracker=False)
    print(f"\n=== {label} ===")
    for m, d in enumerate(sniffs):
        mouse = re.search(r"KK\d+", str(d["unique_id"])).group(0)
        f = np.atleast_1d(d["trial_led_freq"]).astype(float)
        idx = np.atleast_1d(d["trial_idx"]).astype(int) - 1
        for group, keep in (("light ON", f > 0), ("0 Hz control", f == 0)):
            tr = idx[keep]
            if tr.size == 0:
                continue
            lit = np.array([measures(ons[t, :, m], LIGHT_WIN) for t in tr])
            bas = np.array([measures(ons[t, :, m], BSLN_WIN) for t in tr])
            diff = lit - bas
            print(f"  {mouse}  {group:13s} n={tr.size:3d} trials")
            for k, nm in enumerate(NAMES):
                obs, p = paired_perm(diff[:, k])
                base = np.nanmean(bas[:, k])
                print(f"      {nm:16s} baseline {base:7.3f}  ->  change {obs:+7.3f}  p={p:.4f}"
                      + ("  *" if p < 0.05 else ""))
                rows.append([label, mouse, group, nm, base, obs, p, tr.size])
            diffs[(label, mouse, group)] = diff

import csv
with (OUT / "pattern.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["condition", "mouse", "group", "measure", "baseline", "change_vs_own_baseline",
                "p_paired_perm", "n_trials"])
    w.writerows([r[:4] + [round(float(x), 4) if isinstance(x, float) else x for x in r[4:]] for r in rows])
print(f"\nwrote {OUT / 'pattern.csv'}")


# ---------------------------------------------------------------- Figure 7
MICE = sorted({m for (_, m, _) in diffs})
BARS = [("inhibition 4-10 Hz", "light ON", INH, "inh\n4-10"),
        ("inhibition 4-10 Hz", "0 Hz control", CTRL, "0 Hz"),
        ("inhibition 0.25-2 Hz", "light ON", INH, "inh\n0.25-2"),
        ("inhibition 0.25-2 Hz", "0 Hz control", CTRL, "0 Hz"),
        ("stimulation (control)", "light ON", EXC, "stim\n+ctrl"),
        ("stimulation (control)", "0 Hz control", CTRL, "0 Hz")]
UNITS = ["$\\Delta$ median III (s)", "$\\Delta$ CV of III",
         "$\\Delta$ burst fraction", "$\\Delta$ bursts/s"]

fig, axes = plt.subplots(len(MICE), 4, figsize=(7.0, 1.9 * len(MICE)), squeeze=False)
for r, mouse in enumerate(MICE):
    for c, nm in enumerate(NAMES):
        ax = axes[r][c]
        for x, (label, group, col, tick) in enumerate(BARS):
            d = diffs.get((label, mouse, group))
            if d is None:
                continue
            d = d[:, c]
            d = d[~np.isnan(d)]
            if d.size == 0:
                continue
            obs, pv = paired_perm(d)
            ax.bar(x, obs, .74, color=col, alpha=.9 if group == "light ON" else .40,
                   edgecolor="black", lw=.4, hatch="" if group == "light ON" else "///", zorder=1)
            ax.plot(np.full(d.size, x) + RNG.uniform(-.18, .18, d.size), d, "o",
                    ms=1.5, color="black", alpha=.30, mec="none", zorder=2)
            if group == "light ON" and pv < 0.05:
                ax.text(x, ax.get_ylim()[1], "*", ha="center", va="top", fontsize=9)
        ax.axhline(0, color="black", lw=.6, zorder=0)
        ax.set_xticks(range(len(BARS)))
        ax.set_xticklabels([b[3] for b in BARS], fontsize=5)
        ax.set_ylabel(UNITS[c], fontsize=6.5)
        if r == 0:
            ax.set_title(nm, fontsize=7.5)
fig.tight_layout()
fig.subplots_adjust(left=.13)
for r, mouse in enumerate(MICE):          # row label outside the y-axis labels
    bb = axes[r][0].get_position()
    fig.text(.022, bb.y0 + bb.height / 2, f"mouse {r + 1} ({mouse})", rotation=90,
             va="center", ha="center", fontsize=8, weight="bold")
fig.savefig(OUT / "fig7_pattern.png"); fig.savefig(OUT / "fig7_pattern.svg")
print("wrote", OUT / "fig7_pattern.png")
