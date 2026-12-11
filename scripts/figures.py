#!/usr/bin/env python
"""Every figure panel of the sniff-clamp paper, from the working data copy.

  /opt/conda/envs/ece/bin/python -s scripts/figures.py

Figures (see neubrain/projects/sniff-clamp/spine.md):
  Fig 2  stimulation: inhalation raster + mean rate per LED frequency, per mouse
  Fig 3  frequency-response curve with the 6 inhalations/s plateau, per mouse
  Fig 4  inhibition: the same layout, both frequency sets -> the negative result
  Fig 5  stimulation with a familiar odorant present
  Fig 6  entrainment check: inhalation phase relative to the light pulse

House style: one colour = one meaning. BLUE = excitation and ORANGE = inhibition, the historical
optogenetic convention (blue ChR2, orange/yellow halorhodopsin) that Cagatay asked for on 2026-12-06.
NOTE this is deliberately NOT the wavelength: with BiPOLES the colours are swapped, 625 nm red excites
and 455 nm blue inhibits. Every legend must therefore name the wavelength next to the colour, or a
reader will assume blue means 455 nm. Every condition also differs by marker or line style, so the
figure survives greyscale and colour-blind readers. Mice are never pooled (n = 2).
"""
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "external" / "Sniff"))
import sniff_tools as st  # noqa: E402

DATA = Path(os.environ.get("SNIFF_CLAMP_DATA",
                           "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/data"))
OUT = Path(os.environ.get("SNIFF_CLAMP_OUT",
                          "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/figures"))
NFRAMES, SR, EST_LAT, SIGMA = 722, 60, 0.2, 0.25
BSLN_START, LIGHT_ON, WIN = 1, 4 + EST_LAT, (4.2, 8.2)
EXC, INH, CTRL = "#0072B2", "#E69F00", "#999999"      # Okabe-Ito blue / orange / grey
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "figure.dpi": 300})


def load(sessions):
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in sessions])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, BSLN_START, LIGHT_ON, list(WIN), 0.5, classic_tracker=False)
    gauss, _ = st.ins_sniff(ons, BSLN_START, LIGHT_ON, SIGMA, SR)
    return sniffs, ons, gauss


def panel(sessions, colour, fname, title):
    """Raster + mean rate per LED frequency, one column per mouse."""
    sniffs, ons, gauss = load(sessions)
    tvec = np.linspace(-4, 8, NFRAMES) + EST_LAT
    freqs = sorted(set(np.atleast_1d(sniffs[0]["trial_led_freq"]).astype(float)))
    fig, axes = plt.subplots(len(freqs), 2 * len(sniffs), figsize=(3.2 * len(sniffs), 0.78 * len(freqs)),
                             sharex=True, squeeze=False)
    for m, d in enumerate(sniffs):
        f = np.atleast_1d(d["trial_led_freq"]).astype(float)
        idx = np.atleast_1d(d["trial_idx"]).astype(int) - 1
        for row, fs in enumerate(freqs):
            tr = idx[f == fs]
            ax_r, ax_m = axes[row][2 * m], axes[row][2 * m + 1]
            ax_r.eventplot([tvec[ons[t, :, m].astype(bool)] for t in tr], color="black", linewidths=.4)
            c = colour if fs > 0 else CTRL
            ax_m.plot(tvec, gauss[tr, :, m].T, color=c, alpha=.25, lw=.4)
            ax_m.plot(tvec, gauss[tr, :, m].mean(0), color=c, lw=1.2)
            for a in (ax_r, ax_m):
                a.axvspan(0, 4, color=c, alpha=.10, lw=0)
                a.set_xlim(-3, 7)
            ax_m.set_ylim(0, 10)
            ax_r.set_ylabel(("control" if fs == 0 else f"{fs:g} Hz"), fontsize=6)
            if row == 0:
                ax_r.set_title(f"{str(d['unique_id'])[:12]}\ntrials", fontsize=6)
                ax_m.set_title("inhalations/s", fontsize=6)
            if row == len(freqs) - 1:
                for a in (ax_r, ax_m):
                    a.set_xlabel("time from light onset (s)", fontsize=6)
    fig.suptitle(title, fontsize=8, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(OUT / f"{fname}.png"); fig.savefig(OUT / f"{fname}.svg"); plt.close(fig)
    return fname


def freq_curve(sets, fname):
    """Frequency-response per mouse, every trial shown; the saturation panel."""
    fig, axes = plt.subplots(1, len(sets), figsize=(2.3 * len(sets), 2.1), sharey=True, squeeze=False)
    for j, (label, (sessions, colour)) in enumerate(sets.items()):
        ax = axes[0][j]
        sniffs, ons, _ = load(sessions)
        lo, hi = int(WIN[0] * SR), int(WIN[1] * SR)
        for m, d in enumerate(sniffs):
            f = np.atleast_1d(d["trial_led_freq"]).astype(float)
            idx = np.atleast_1d(d["trial_idx"]).astype(int) - 1
            rate = ons[idx, lo:hi, m].sum(1) / (WIN[1] - WIN[0])
            u = np.unique(f)
            mk = "o" if m == 0 else "s"
            ax.plot(f + (m - .5) * .12, rate, mk, color=colour, alpha=.25, ms=2.2, mec="none")
            ax.plot(u, [rate[f == x].mean() for x in u], mk + "-", color=colour, ms=4, lw=1.2,
                    mfc="white", label=f"mouse {m + 1}")
        ax.axhline(6, color="black", ls=":", lw=.8)
        ax.text(ax.get_xlim()[1], 6.1, "6 inh/s", ha="right", fontsize=5.5)
        ax.set_xlabel("light pulse frequency (Hz)"); ax.set_title(label, fontsize=7)
        ax.set_ylim(0, 9); ax.legend(frameon=False, fontsize=5.5)
    axes[0][0].set_ylabel("inhalations/s during light")
    fig.tight_layout(); fig.savefig(OUT / f"{fname}.png"); fig.savefig(OUT / f"{fname}.svg"); plt.close(fig)
    return fname


def entrainment(sessions, fname):
    """Inhalation phase within the light-pulse cycle, PER FREQUENCY.

    The camera runs at 60 fps, so a light cycle holds 30 frames at 2 Hz but only 7.5 at 8 Hz
    and 6 at 10 Hz. Above ~4 Hz the phase can take only a handful of values and the vector
    strength rises for that reason alone, not because breathing is entrained. Each panel is
    therefore labelled with its frames per cycle, and panels with < 10 are marked unreliable.
    """
    sniffs, ons, _ = load(sessions)
    freqs = sorted(f for f in set(np.atleast_1d(sniffs[0]["trial_led_freq"]).astype(float)) if f > 0)
    fig, axes = plt.subplots(len(sniffs), len(freqs), figsize=(1.5 * len(freqs), 1.6 * len(sniffs)),
                             sharey="row", squeeze=False)
    for m, d in enumerate(sniffs):
        f = np.atleast_1d(d["trial_led_freq"]).astype(float)
        idx = np.atleast_1d(d["trial_idx"]).astype(int) - 1
        for j, fs in enumerate(freqs):
            ph = []
            for t in idx[f == fs]:
                on = np.flatnonzero(ons[t, int(LIGHT_ON * SR):int((LIGHT_ON + 4) * SR), m]) / SR
                ph.append((on * fs) % 1.0)
            ph = np.concatenate(ph) if ph else np.array([0.])
            fpc = SR / fs                               # frames per light cycle
            nb = max(4, min(12, int(fpc)))              # never more bins than the sampling supports
            ax = axes[m][j]
            ok = fpc >= 10
            ax.hist(ph, bins=nb, range=(0, 1), color=EXC if ok else CTRL, edgecolor="white", lw=.4)
            ax.axhline(ph.size / nb, color="black", ls="--", lw=.7)
            r = abs(np.mean(np.exp(2j * np.pi * ph)))
            ax.set_title(f"{fs:g} Hz  ({fpc:.1f} fr/cycle)", fontsize=5.5,
                         color="black" if ok else CTRL)
            ax.text(.03, .96, f"VS {r:.2f}\nn={ph.size}" + ("" if ok else "\nUNDERSAMPLED"),
                    transform=ax.transAxes, va="top", fontsize=5)
            ax.set_yticks([])
            if m == len(sniffs) - 1:
                ax.set_xlabel("phase", fontsize=5.5)
        axes[m][0].set_ylabel(str(d["unique_id"])[:12], fontsize=6)
    fig.suptitle("Figure 6  Light pulses do not entrain single inhalations.\n"
                 "Grey panels are undersampled by the 60 fps camera and cannot be interpreted.",
                 fontsize=7)
    fig.tight_layout(rect=[0, 0, 1, .90])
    fig.savefig(OUT / f"{fname}.png"); fig.savefig(OUT / f"{fname}.svg"); plt.close(fig)
    return fname


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    made = [
        panel(["230313_KK045", "230313_KK046"], EXC, "fig2_stimulation",
              "Figure 2  Red-light stimulation of preBotC drives breathing (625 nm)"),
        freq_curve({"stimulation, no odour": (["230313_KK045", "230313_KK046"], EXC),
                    "stimulation, odour present": (["230316_KK045", "230316_KK046"], EXC),
                    "inhibition (455 nm)": (["230309_KK045", "230309_KK046"], INH)},
                   "fig3_frequency_response"),
        panel(["230309_KK045", "230309_KK046"], INH, "fig4a_inhibition_fast",
              "Figure 4a  Unilateral blue-light inhibition, 4-10 Hz (455 nm)"),
        panel(["230315_KK045", "230315_KK046"], INH, "fig4b_inhibition_slow",
              "Figure 4b  Unilateral blue-light inhibition, 0.25-2 Hz"),
        panel(["230316_KK045", "230316_KK046"], EXC, "fig5_stimulation_odour",
              "Figure 5  Stimulation with a familiar odorant present"),
        entrainment(["230313_KK045", "230313_KK046"], "fig6_entrainment"),
    ]
    print("wrote to", OUT)
    for f in made:
        print("  ", f + ".png/.svg")


if __name__ == "__main__":
    main()
