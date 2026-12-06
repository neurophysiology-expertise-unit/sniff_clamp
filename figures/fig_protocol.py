#!/usr/bin/env python
"""Figure 1 for the JoVE Method Article: what the procedure is, start to finish.

  /opt/conda/envs/ece/bin/python -s figures/fig_protocol.py [--out DIR]

Panels
  a  the procedure as a flowchart, with the waiting times that set the schedule
  b  targeting: one AAV-CaMKII-BiPOLES injection and one fibre, unilateral preBotC
  c  the head-fixed rig: thermal camera under the nostrils, two odour ports, patch cord
  d  one frame of the thermal video, nostril region boxed

The histology panel was dropped on 2026-12-06 (Cagatay): no KK045/KK046 section exists on
any mounted share, and the one block that does have BiPOLES scans is a different line. Its
slot now holds a real thermal frame, which shows what the measurement actually sees.

SCOPE, confirmed by Cagatay 2026-12-06: behaviour only. The sniff-clamp sessions carry
no Neuropixels data (probe / region / sorting_algorithm are empty in all 12 sessions and
no file holds a spike field), so no recording stage appears in this flowchart.

House style: figures/paper_style.py. Blue = excitation, orange/red = inhibition, the
historical optogenetic code, NOT the wavelength.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import C, style, panel, apply_rc, figsize, DOUBLE_MM  # noqa: E402

ASSET = HERE / "assets" / "mouse_nih_bioart_279.png"   # NIH BioArt, public domain; see assets/LICENSE.md
FRAME = HERE / "assets" / "flir_KK046_230309_snout.png"  # one raw FLIR frame, KK046 230309, trial 072649

# (label, waiting time printed under the arrow that LEAVES this box)
STEPS = [("Surgery\nAAV-CaMKII-BiPOLES\n150 nl + fibre\n+ head plate", "≥ 5 d recovery"),
         ("Handling and\nhead-restraint\nhabituation", "3–4 d"),
         ("Odour\nfamiliarization\n4–6 odorants,\n10 trials each", "4 d"),
         ("Light sessions\nexcitation,\ninhibition,\n+ odour", "2–3 weeks\nafter surgery"),
         ("Perfusion and\nhistology\nexpression\n+ fibre tract", None)]


def flow(ax):
    """Landscape: the five stages left to right, waiting times over the arrows."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    n = len(STEPS)
    w, gap = .168, .028
    x0 = (1 - (n * w + (n - 1) * gap)) / 2
    for i, (txt, wait) in enumerate(STEPS):
        x = x0 + i * (w + gap)
        fc = {0: "#DCE3EE", 3: "#DCE3EE"}.get(i, "#F2F2F2")
        ax.add_patch(FancyBboxPatch((x, .06), w, .62, boxstyle="round,pad=0.006,rounding_size=.03",
                                    linewidth=.8, edgecolor=C["ink"], facecolor=fc))
        ax.text(x + w / 2, .37, txt, ha="center", va="center", fontsize=5.0, color=C["ink"])
        if wait:
            ax.add_patch(FancyArrowPatch((x + w + .004, .37), (x + w + gap - .004, .37),
                                         arrowstyle="-|>", mutation_scale=7,
                                         linewidth=.8, color=C["ink"]))
            ax.text(x + w + gap / 2, .82, wait, ha="center", va="center",
                    fontsize=4.8, color=C["ink"], style="italic", linespacing=1.1)


def targeting(ax):
    ax.set_xlim(-3.0, 3.0); ax.set_ylim(-6.6, 1.1); ax.axis("off")
    ax.set_aspect("equal")
    # brainstem outline, schematic coronal section at AP -6.96
    ax.add_patch(FancyBboxPatch((-2.2, -5.1), 4.4, 5.0, boxstyle="round,pad=0,rounding_size=.9",
                                linewidth=.9, edgecolor=C["ink"], facecolor="#FAFAFA"))
    ax.plot([0, 0], [-5.1, -.1], color=C["ink"], lw=.5, ls=":")       # midline
    for side in (-1, 1):                                               # preBotC, both sides
        ax.add_patch(Circle((side * 1.25, -4.175), .42, facecolor="#DCE3EE",
                            edgecolor=C["ink"], lw=.7))

    ax.text(-1.25, -3.62, "preBötC", ha="center", va="bottom", fontsize=5.0, alpha=.6)
    # the fibre, unilateral, 0.175 mm above the injection
    ax.add_patch(Rectangle((1.25 - .10, -4.00), .20, 4.10, facecolor="#CFCFCF",
                           edgecolor=C["ink"], lw=.6))
    ax.plot(1.25, -4.175, marker="v", ms=3.6, color=C["exc"])
    ax.annotate("fibre tip\nDV 4.00", (1.40, -2.4), (2.25, -2.0), fontsize=5.0,
                arrowprops=dict(arrowstyle="-", lw=.6, color=C["ink"]), ha="left", va="center")
    ax.annotate("150 nl\nDV 4.175", (1.68, -4.30), (2.25, -4.9), fontsize=5.0,
                arrowprops=dict(arrowstyle="-", lw=.6, color=C["ink"]), ha="left", va="center")
    ax.text(0, .60, "AP −6.96, ML 1.25 mm from bregma\n(unilateral)",
            ha="center", va="center", fontsize=5.4)
    ax.text(-2.9, -5.75, "625 nm → excitation", color=C["exc"], fontsize=5.2, ha="left")
    ax.text(-2.9, -6.20, "455 nm → inhibition", color=C["inh"], fontsize=5.2, ha="left")



def mouse_grey():
    """The NIH BioArt mouse, greyscaled so it adds no colour that carries meaning."""
    import numpy as np
    from matplotlib.image import imread
    im = imread(ASSET)                       # RGBA, 0-1, nose at the left edge
    g = im[..., :3] @ [.299, .587, .114]
    g = .32 + .68 * g                        # lift it: line art stays line art in print
    return np.dstack([g, g, g, im[..., 3]])


# where the drawing's landmarks sit, as a fraction of its own box (measured, not guessed)
NOSE_YF, SKULL_YF, SNOUT_BOT_YF = .238, .111, .360


def rig(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 7.4); ax.axis("off")
    ax.set_aspect("equal")
    ax.add_patch(FancyBboxPatch((.3, .4), 9.4, 6.4, boxstyle="round,pad=0,rounding_size=.25",
                                linewidth=.8, edgecolor=C["ink"], facecolor="none", ls="--"))
    ax.text(5, 7.05, "light- and sound-proof box", ha="center", fontsize=5.2)

    img = mouse_grey()
    W, H = 4.70, 4.70 * img.shape[0] / img.shape[1]
    X0, Y1 = 4.15, 5.14                      # left edge (= nose) and top of the drawing
    ax.imshow(img, extent=[X0, X0 + W, Y1 - H, Y1], zorder=2, interpolation="bilinear")
    nose_y = Y1 - NOSE_YF * H
    skull_y = Y1 - SKULL_YF * H

    # head plate on the skull, just in front of the ear, and the patch cord leaving it
    ax.add_patch(FancyBboxPatch((X0 + .40, skull_y - .02), .52, .22,
                                boxstyle="round,pad=0,rounding_size=.07",
                                linewidth=.8, edgecolor=C["ink"], facecolor="#C9C9C9", zorder=3))
    ax.plot([X0 + .70, X0 + 1.95], [skull_y + .20, 6.30], color=C["ink"], lw=1.5,
            solid_capstyle="round", zorder=3)
    ax.text(X0 + 2.10, 6.35, "patch cord\n625 + 455 nm", fontsize=5.0, va="center", ha="left")
    ax.annotate("head plate", (X0 + .42, skull_y + .09), (X0 - .55, 5.95), fontsize=5.0,
                arrowprops=dict(arrowstyle="-", lw=.6, color=C["ink"]), ha="center", va="center")

    # two odour ports, delivering to the nose
    for dy in (.26, -.16):
        ax.annotate("", (X0 - .13, nose_y + dy * .5), (X0 - 1.80, nose_y + dy * 1.6),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=.9, color=C["ink"]))
    ax.text(1.45, 5.30, "odour ports\n(left / right)", fontsize=5.0, ha="center", va="center")

    # thermal camera below the snout, nostrils in frame
    ax.add_patch(FancyBboxPatch((3.05, 1.05), 2.10, .78, boxstyle="round,pad=0,rounding_size=.12",
                                linewidth=.8, edgecolor=C["ink"], facecolor="#DCE3EE", zorder=3))
    ax.text(4.10, 1.44, "thermal camera", ha="center", va="center", fontsize=5.0, zorder=4)
    ax.annotate("", (X0 + .06, Y1 - SNOUT_BOT_YF * H - .04), (4.10, 1.92),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=.9, color=C["ink"]))
    ax.text(4.75, 2.65, "60 fps,\nnostrils in frame", fontsize=5.0, ha="left", va="center")


def thermal(ax):
    """One frame of the 60 fps thermal video, as the camera in panel c sees it."""
    from matplotlib.image import imread
    im = imread(FRAME)
    ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(.8); sp.set_color(C["ink"])
    ax.add_patch(Rectangle((78, 34), 46, 38, linewidth=.8, edgecolor=C["ink"],
                           facecolor="none", ls="--"))
    from matplotlib.patheffects import withStroke
    halo = [withStroke(linewidth=1.4, foreground="#000000")]
    ax.annotate("nostrils", (124, 44), (150, 18), fontsize=5.0, color="#FFFFFF",
                arrowprops=dict(arrowstyle="-", lw=.6, color="#FFFFFF"), va="center",
                path_effects=halo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/sysfs01/users/cagatay/code/neubrain/"
                                     "projects/sniff-clamp/jove/figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    apply_rc(plt)
    fig = plt.figure(figsize=figsize(DOUBLE_MM, 112))
    gs = fig.add_gridspec(2, 3, height_ratios=[.58, 1.0], width_ratios=[.85, 1.25, 1.0],
                          hspace=.10, wspace=.22)
    ax_a = fig.add_subplot(gs[0, :]); flow(ax_a);      panel(ax_a, "a", "Procedure")
    ax_b = fig.add_subplot(gs[1, 0]); targeting(ax_b); panel(ax_b, "b", "Targeting")
    ax_c = fig.add_subplot(gs[1, 1]); rig(ax_c);       panel(ax_c, "c", "Head-fixed rig")
    ax_d = fig.add_subplot(gs[1, 2]); thermal(ax_d);   panel(ax_d, "d", "Thermal frame")
    for ax in (ax_b, ax_c, ax_d):
        ax.set_anchor("N")          # equal aspect shrinks the box; keep the tops in line
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"Figure_1.{ext}", dpi=600, bbox_inches="tight")
    print(f"wrote {out}/Figure_1.(pdf|svg|png)")


if __name__ == "__main__":
    main()
