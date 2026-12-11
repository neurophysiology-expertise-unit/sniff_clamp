#!/usr/bin/env python
"""ONE Representative Results figure for the JoVE Method Article, panels a-f.

  /opt/conda/envs/ece/bin/python -s figures/fig_results.py [--out DIR]

A protocol paper needs one anticipated-results figure with many panels, not six
separate figures (Cagatay, 2026-12-06). Panels a-c show THREE representative
trials per condition; d-f carry the quantification across both mice.

"Representative" is chosen deterministically, never by eye: the three trials whose
breathing rate in the light window is closest to the median of that condition.
pick_examples() is the only selection rule in this file, and the legend says so.

House style: figures/paper_style.py (NPG palette, MEANING table, self-test).
Colors follow the historical optogenetic code - BLUE excitation, ORANGE/RED
inhibition - which is deliberately NOT the wavelength, because BiPOLES inverts it.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "external" / "Sniff"))
from paper_style import C, MARKER, style, panel, apply_rc, figsize, DOUBLE_MM  # noqa: E402
import sniff_tools as st  # noqa: E402

DATA = Path(os.environ.get("SNIFF_CLAMP_DATA",
                           "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/data"))
PATTERN = HERE.parent / "results" / "pattern.csv"
NFRAMES, SR, EST_LAT, SIGMA = 722, 60, 0.2, 0.25
BSLN_START, LIGHT_ON = 1, 4 + EST_LAT
WIN, BSLN_WIN = (4.2, 8.2), (0.2, 4.2)
BOUT_III, MINRUN = 1 / 6, 3
NEX = 3                                   # representative trials per condition

SESS = {"stim":      ["230313_KK045", "230313_KK046"],
        "stim_odor": ["230316_KK045", "230316_KK046"],
        "inh_fast":  ["230309_KK045", "230309_KK046"],
        "inh_slow":  ["230315_KK045", "230315_KK046"]}
EXAMPLE_MOUSE = 1                         # KK046; panels d-f show both mice
EX_FREQ = {"stim": 10.0, "inh_slow": 1.0, "stim_odor": 10.0}


def load(key):
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in SESS[key]])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, BSLN_START, LIGHT_ON, list(WIN), 0.5,
                           classic_tracker=False)
    gauss, _ = st.ins_sniff(ons, BSLN_START, LIGHT_ON, SIGMA, SR)
    return sniffs, ons, gauss


def rate(ons, trials, m, win=WIN):
    lo, hi = int(win[0] * SR), int(win[1] * SR)
    return ons[trials, lo:hi, m].sum(1) / (win[1] - win[0])


def pick_examples(ons, trials, m, k=NEX):
    """The k trials closest to the median rate of this condition. No eyeballing."""
    r = rate(ons, trials, m)
    return trials[np.argsort(np.abs(r - np.median(r)))[:k]]


def trials_of(d, freq=None, zero=False):
    f = np.atleast_1d(d["trial_led_freq"]).astype(float)
    idx = np.atleast_1d(d["trial_idx"]).astype(int) - 1
    return idx[(f == 0) if zero else (f == freq)]


def measures(row, win):
    lo, hi = int(win[0] * SR), int(win[1] * SR)
    fr = np.flatnonzero(row[lo:hi])
    if fr.size < 3:
        return [np.nan] * 4
    iii = np.diff(fr) / SR
    short = iii < BOUT_III
    nb, run = 0, 0
    for s in short:
        run = run + 1 if s else 0
        if run == MINRUN:
            nb += 1
    return [np.median(iii), iii.std(ddof=1) / iii.mean(), short.mean(), nb / (win[1] - win[0])]


COND = {"inh_fast": "inhibition 4-10 Hz", "inh_slow": "inhibition 0.25-2 Hz",
        "stim": "stimulation (control)"}
MOUSE = ["KK045", "KK046"]


def reported(key, m, measure="burst fraction"):
    """Effect and p-value as the paper reports them, read from results/pattern.csv.

    The figure must NOT re-run the permutation test. A second draw of the same
    test lands a fraction of a percent away (Monte Carlo error over 10,000
    sign flips), and the paper would then carry two p-values for one result.
    scripts/pattern_inhibition.py is the analysis of record; this reads it.
    """
    with PATTERN.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if (r["condition"] == COND[key] and r["mouse"] == MOUSE[m]
                    and r["group"] == "light ON" and r["measure"] == measure):
                return float(r["change_vs_own_baseline"]), float(r["p_paired_perm"])
    raise KeyError(f"{measure} for {key}/{MOUSE[m]} is not in {PATTERN}")


# --------------------------------------------------------------- panels a-c
def example_panel(ax, key, colour, label, stats):
    """3 control trials over 3 light trials, inhalation onsets as ticks."""
    sniffs, ons, _ = load(key)
    m, d = EXAMPLE_MOUSE, None
    d = sniffs[m]
    fs = EX_FREQ[key]
    tvec = np.linspace(-4, 8, NFRAMES) + EST_LAT
    ex_lit = pick_examples(ons, trials_of(d, freq=fs), m)
    ex_ctl = pick_examples(ons, trials_of(d, zero=True), m)
    ax.axvspan(0, 4, color=colour, alpha=.12, lw=0, zorder=0)
    for j, t in enumerate(ex_ctl):
        ax.eventplot(tvec[ons[t, :, m].astype(bool)], lineoffsets=NEX * 2 - j - .5,
                     linelengths=.78, color=C["ctrl"], linewidths=.9)
    for j, t in enumerate(ex_lit):
        ax.eventplot(tvec[ons[t, :, m].astype(bool)], lineoffsets=NEX - j - .5,
                     linelengths=.78, color=colour, linewidths=.9)
    ax.set_xlim(-2, 6); ax.set_ylim(0, NEX * 2)
    ax.set_yticks([NEX * 1.5, NEX * .5])
    ax.set_yticklabels(["0 Hz", f"{fs:g} Hz"])
    ax.set_xlabel("time from light onset (s)")
    for t, grp in [(ex_ctl, "0 Hz"), (ex_lit, f"{fs:g} Hz")]:
        for tr in t:
            stats.append([label, grp, int(tr), round(float(rate(ons, np.array([tr]), m)[0]), 3)])
    style(ax)


# --------------------------------------------------------------- panel d
def freq_panel(ax, stats):
    for key, col, lab in [("stim", C["exc"], "excitation (625 nm)"),
                          ("stim_odor", C["exc"], "excitation + odor"),
                          ("inh_fast", C["inh"], "inhibition (455 nm)")]:
        sniffs, ons, _ = load(key)
        ls = "--" if key == "stim_odor" else "-"
        for m, d in enumerate(sniffs):
            f = np.atleast_1d(d["trial_led_freq"]).astype(float)
            u = np.unique(f)
            mk = MARKER["mouse1"] if m == 0 else MARKER["mouse2"]
            y = [rate(ons, trials_of(d, freq=x), m).mean() for x in u]
            ax.plot(u, y, mk + ls, color=col, ms=3, lw=1.0, mfc="white", mew=.9)
            for x, v in zip(u, y):
                stats.append([f"d {lab}", f"mouse{m + 1}", float(x), round(float(v), 3)])
    ax.axhline(6, color=C["ink"], ls=":", lw=.7)
    ax.text(10, 6.15, "6 inh/s", ha="right", fontsize=6, color=C["ink"])
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=C["exc"], ls="-", label="excitation 625 nm"),
                       Line2D([], [], color=C["exc"], ls="--", label="excitation + odor"),
                       Line2D([], [], color=C["inh"], ls="-", label="inhibition 455 nm"),
                       Line2D([], [], color=C["ink"], ls="none", marker="o", mfc="white",
                              ms=3, label="mouse 1"),
                       Line2D([], [], color=C["ink"], ls="none", marker="s", mfc="white",
                              ms=3, label="mouse 2")],
              frameon=False, fontsize=5.4, loc="lower right", handlelength=1.4,
              labelspacing=.25, borderpad=.1)
    ax.set_xlabel("light pulse frequency (Hz)")
    ax.set_ylabel("inhalations/s")
    ax.set_ylim(0, 8)
    style(ax)


# --------------------------------------------------------------- panel e
def phase_panel(ax, stats):
    sniffs, ons, _ = load("stim")
    fs, nb = 4.0, 12
    for m, d in enumerate(sniffs):
        tr = trials_of(d, freq=fs)
        lo, hi = int(WIN[0] * SR), int(WIN[1] * SR)
        fr = np.concatenate([np.flatnonzero(ons[t, lo:hi, m]) for t in tr])
        ph = (fr / SR * fs) % 1.0
        r = np.abs(np.exp(2j * np.pi * ph).mean())
        h, edges = np.histogram(ph, bins=nb, range=(0, 1))
        ax.step(edges[:-1], h / h.sum(), where="post",
                color=C["exc"], ls="-" if m == 0 else "--", lw=1.0)
        ax.text(.97, .95 - .13 * m, f"mouse {m + 1}  VS {r:.2f}", transform=ax.transAxes,
                fontsize=6, color=C["exc"], ha="right", va="top")
        stats.append(["e entrainment 4 Hz", f"mouse{m + 1}", round(float(r), 3), int(ph.size)])
    ax.axhline(1 / nb, color=C["ink"], ls=":", lw=.7)
    ax.set_xlabel("phase in the 4 Hz light cycle")
    ax.set_ylabel("fraction")
    ax.set_ylim(0, .26)
    style(ax)


# --------------------------------------------------------------- panel f
def bout_panel(ax, stats):
    groups = [("inh_fast", "inh\n4-10", C["inh"]), ("inh_slow", "inh\n0.25-2", C["inh"]),
              ("stim", "stim\n+ctrl", C["exc"])]
    w = .36
    for gi, (key, tick, col) in enumerate(groups):
        sniffs, ons, _ = load(key)
        for m, d in enumerate(sniffs):
            f = np.atleast_1d(d["trial_led_freq"]).astype(float)
            idx = np.atleast_1d(d["trial_idx"]).astype(int) - 1
            tr = idx[f > 0]
            diff = np.array([measures(ons[t, :, m], WIN)[2] - measures(ons[t, :, m], BSLN_WIN)[2]
                             for t in tr])
            obs, pv = reported(key, m)
            # fails loudly if the plotted data drift away from the reported analysis
            assert abs(float(np.nanmean(diff)) - obs) < 5e-4, (
                f"{key} mouse{m + 1}: figure {np.nanmean(diff):.4f} "
                f"!= reported {obs:.4f} -- rerun scripts/pattern_inhibition.py")
            x = gi + (m - .5) * w
            ax.bar(x, obs, w * .86, color=col, alpha=.95 if m else .55,
                   edgecolor=C["ink"], lw=.5, zorder=1)
            if pv < .05:
                ax.annotate("*", (x, obs), textcoords="offset points",
                            xytext=(0, 3 if obs > 0 else -11), ha="center", fontsize=9)
            stats.append([f"f bout fraction {tick}".replace("\n", " "), f"mouse{m + 1}",
                          round(float(obs), 4), round(float(pv), 4)])
    ax.axhline(0, color=C["ink"], lw=.6)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_ylabel("$\\Delta$ bout fraction")
    ax.set_ylim(-.22, .52)
    ax.text(.02, .97, "light: mouse 1\ndark: mouse 2", transform=ax.transAxes,
            fontsize=5.0, va="top", color=C["ink"], linespacing=1.2)
    style(ax)


def first_last_panel(ax, stats):
    """First three versus last three presentations of each frequency, same session.

    The no-light trials are interleaved with the rest, so they carry whatever drifts
    over a session; the stimulated frequencies are read against them.
    """
    sniffs, ons, _ = load("stim")
    for m, d in enumerate(sniffs):
        for f in (0.0, 4.0, 6.0, 8.0, 10.0):
            tr = np.sort(trials_of(d, freq=f, zero=(f == 0)))
            if tr.size < 6:
                continue
            r = rate(ons, tr, m)                      # presentation order
            early, late = r[:3].mean(), r[-3:].mean()
            col = C["ctrl"] if f == 0 else C["exc"]
            ax.plot([0, 1], [early, late], color=col, lw=.8, zorder=2 if f else 3,
                    marker=MARKER[f"mouse{m + 1}"], ms=2.4, mfc=col, mec=col)
            stats.append([f"g first-last {f:g} Hz", f"mouse{m + 1}",
                          round(float(early), 3), round(float(late), 3)])
    ax.set_xlim(-.28, 1.28)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["first 3", "last 3"])
    ax.set_ylabel("inhalations/s")
    ax.text(.02, .98, "4-10 Hz", transform=ax.transAxes, fontsize=5.4, va="top",
            color=C["exc"])
    ax.text(.02, .86, "0 Hz control", transform=ax.transAxes, fontsize=5.4, va="top",
            color="#8A8A8A")
    ax.text(.02, .76, "circle: mouse 1\nsquare: mouse 2", transform=ax.transAxes,
            fontsize=5.0, va="top", color=C["ink"], linespacing=1.2)
    style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/sysfs01/users/cagatay/code/neubrain/"
                                     "projects/sniff-clamp/jove/figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    apply_rc(plt)
    stats = []

    # Two rows with different panel counts need SUBFIGURES, not one gridspec: with the
    # rows spanning different column slices, constrained layout collapses the axes to
    # zero and silently gives up, which is what put the labels on top of each other.
    fig = plt.figure(figsize=figsize(DOUBLE_MM, 118), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.08])
    ax = top.subplots(1, 3)
    example_panel(ax[0], "stim", C["exc"], "a excitation", stats)
    panel(ax[0], "a", "Excitation drives\nbreathing")
    example_panel(ax[1], "inh_slow", C["inh"], "b inhibition", stats)
    panel(ax[1], "b", "Inhibition\nregularizes it")
    example_panel(ax[2], "stim_odor", C["exc"], "c excitation + odor", stats)
    panel(ax[2], "c", "Excitation with\nan odor")
    bx = bot.subplots(1, 4)
    freq_panel(bx[0], stats);       panel(bx[0], "d", "Rate saturates\nnear 6/s")
    phase_panel(bx[1], stats);      panel(bx[1], "e", "Pulses do not\nentrain breaths")
    bout_panel(bx[2], stats);      panel(bx[2], "f", "Bouts fall where\nbouts occur")
    first_last_panel(bx[3], stats); panel(bx[3], "g", "The drive does\nnot habituate")

    # sniff_tools' plotting helpers call plt.tight_layout(), which replaces the layout
    # engine of whatever figure is current -- ours. Re-assert it after the panels exist.
    fig.set_layout_engine("constrained")

    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"Figure_2.{ext}", dpi=600)
    with (out / "Figure_2_stats.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "series", "value_or_x", "value_or_p"])
        w.writerows(stats)
    print(f"wrote {out}/Figure_2.(pdf|svg|png) and Figure_2_stats.csv")


if __name__ == "__main__":
    main()
