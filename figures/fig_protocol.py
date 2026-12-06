#!/usr/bin/env python
"""Figure 1 for the JoVE Method Article: what the procedure is, start to finish.

  /opt/conda/envs/ece/bin/python -s figures/fig_protocol.py [--out DIR]

Panels
  a  the procedure as a flowchart, with the waiting times that set the schedule
  b  targeting: one AAV-CaMKII-BiPOLES injection and one fibre, unilateral preBotC
  c  the head-fixed rig: thermal camera under the nostrils, two odour ports, patch cord
  d  reserved for the histology photograph (expression + fibre tract) -- not drawn here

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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import C, style, panel, apply_rc, figsize, DOUBLE_MM  # noqa: E402

# (label, waiting time printed under the arrow that LEAVES this box)
STEPS = [("Surgery\nAAV-CaMKII-BiPOLES 150 nl\n+ fibre + head plate", "≥ 5 d\nrecovery"),
         ("Handling and\nhead-restraint habituation", "3–4 d"),
         ("Odour familiarization\n4–6 odorants, 10 trials each", "4 d"),
         ("Light sessions\nexcitation / inhibition / + odour", "2–3 weeks\nafter surgery"),
         ("Perfusion and histology\nexpression + fibre tract", None)]


def flow(ax):
    ax.set_xlim(0, 1); ax.set_ylim(-.05, 1.04); ax.axis("off")
    n = len(STEPS)
    h, gap = .145, .068
    top = .97
    for i, (txt, wait) in enumerate(STEPS):
        y = top - i * (h + gap) - h
        fc = {0: "#DCE3EE", 3: "#DCE3EE"}.get(i, "#F2F2F2")
        ax.add_patch(FancyBboxPatch((.02, y), .68, h, boxstyle="round,pad=0.006,rounding_size=.02",
                                    linewidth=.8, edgecolor=C["ink"], facecolor=fc))
        ax.text(.36, y + h / 2, txt, ha="center", va="center", fontsize=5.6, color=C["ink"])
        if wait:
            ax.add_patch(FancyArrowPatch((.36, y - .004), (.36, y - gap + .004),
                                         arrowstyle="-|>", mutation_scale=7,
                                         linewidth=.8, color=C["ink"]))
            ax.text(.74, y - gap / 2, wait, ha="left", va="center", fontsize=5.0,
                    color=C["ink"], style="italic")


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

    ax.text(-1.25, -4.85, "preBötC", ha="center", va="top", fontsize=5.0, alpha=.6)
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



def rig(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 8.2); ax.axis("off")
    ax.set_aspect("equal")
    ax.add_patch(FancyBboxPatch((.4, .5), 9.2, 7.0, boxstyle="round,pad=0,rounding_size=.25",
                                linewidth=.8, edgecolor=C["ink"], facecolor="none", ls="--"))
    ax.text(5, 7.85, "light- and sound-proof box", ha="center", fontsize=5.2)

    # mouse: head (circle) + snout (triangle pointing left), head plate as a bar ON TOP
    hx, hy, hr = 5.6, 4.3, 1.3
    ax.add_patch(Circle((hx, hy), hr, facecolor="#F2F2F2", edgecolor=C["ink"], lw=.8))
    ax.add_patch(plt.Polygon([[hx - hr + .1, hy + .62], [hx - hr + .1, hy - .62],
                              [hx - hr - 1.5, hy]], closed=True,
                             facecolor="#F2F2F2", edgecolor=C["ink"], lw=.8))
    ax.add_patch(FancyBboxPatch((hx - .95, hy + hr - .06), 1.9, .34,
                                boxstyle="round,pad=0,rounding_size=.1",
                                linewidth=.8, edgecolor=C["ink"], facecolor="#CFCFCF"))
    ax.annotate("head plate", (hx + .95, hy + hr + .11), (hx + 2.2, hy + 1.95), fontsize=5.0,
                arrowprops=dict(arrowstyle="-", lw=.6, color=C["ink"]), ha="left", va="center")

    # patch cord out of the implant, up and to the right
    ax.plot([hx + .2, hx + 2.3], [hy + hr + .25, hy + 2.7], color=C["ink"], lw=1.5,
            solid_capstyle="round")
    ax.text(hx + 2.45, hy + 2.75, "patch cord\n625 + 455 nm", fontsize=5.0, va="center", ha="left")

    # two odour ports, one each side of the snout
    nose = hx - hr - 1.5
    for dy in (.62, -.62):
        ax.annotate("", (nose - .18, hy + dy * .55), (nose - 1.55, hy + dy * 1.75),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=6, lw=.8, color=C["ink"]))
    ax.text(nose - 1.45, hy + 2.15, "odour ports\n(left / right)", fontsize=5.0,
            ha="center", va="center")

    # thermal camera below the nose, looking up at the nostrils
    ax.add_patch(FancyBboxPatch((nose - 1.25, 1.15), 2.6, .8,
                                boxstyle="round,pad=0,rounding_size=.12",
                                linewidth=.8, edgecolor=C["ink"], facecolor="#DCE3EE"))
    ax.text(nose + .05, 1.55, "thermal camera", ha="center", va="center", fontsize=5.0)
    ax.annotate("", (nose + .15, hy - .45), (nose + .05, 2.05),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=6, lw=.8, color=C["ink"]))
    ax.text(nose + .45, 2.85, "60 fps,\nnostrils in frame", fontsize=5.0, ha="left", va="center")


def histology(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linestyle("--"); sp.set_linewidth(.8)
        sp.set_color(C["ink"])
    ax.text(.5, .56, "histology photograph", ha="center", va="center",
            fontsize=6.4, transform=ax.transAxes)
    ax.text(.5, .40, "coronal section: BiPOLES expression and the fibre tract,\n"
                     "preBötC outlined, 500 µm scale bar\n(to be supplied)",
            ha="center", va="center", fontsize=5.2, transform=ax.transAxes, color="#666666")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/sysfs01/users/cagatay/code/neubrain/"
                                     "projects/sniff-clamp/jove/figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    apply_rc(plt)
    fig, axes = plt.subplots(2, 2, figsize=figsize(DOUBLE_MM, 128),
                             gridspec_kw={"width_ratios": [1.2, 1.0]})
    flow(axes[0][0]);      panel(axes[0][0], "a", "Procedure")
    targeting(axes[0][1]); panel(axes[0][1], "b", "Targeting")
    rig(axes[1][0]);       panel(axes[1][0], "c", "Head-fixed rig")
    histology(axes[1][1]); panel(axes[1][1], "d", "Expression")
    fig.tight_layout(w_pad=1.6, h_pad=2.2)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"Figure_1.{ext}", dpi=600)
    print(f"wrote {out}/Figure_1.(pdf|svg|png)")


if __name__ == "__main__":
    main()
