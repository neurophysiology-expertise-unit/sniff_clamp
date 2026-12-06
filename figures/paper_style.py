"""paper_style.py — one palette and one axis style for every figure in THIS paper.

Copy this file into your paper repo (e.g. figures/paper_style.py) and fill the
MEANING table for your paper. Colour has to read as meaning, so each semantic role
is defined once here and imported by every `fig_*.py`; then "our method" cannot be
one blue in figure 2 and a different blue in figure 5.

Convention (lab standard, from aon_pir_rev's MATLAB plots):
  - the NPG (Nature Publishing Group) palette;
  - one colour = one MEANING, constant across every figure in the paper;
  - a two-level contrast is one hue at two lightnesses, not two hues;
  - where shape can separate items (cell types, conditions), use MARKERS, not colour;
  - box off, ticks out and long, base font 8 pt, labels 1.2x, titles 1.0x;
  - export pdf + svg + png at 600 dpi with editable vector text, and write the
    plotted values to a `_stats.csv` beside each figure;
  - column widths: single 89 mm, double 183 mm (Nature); set figsize in these.

Run this file directly (`python paper_style.py`) for the self-test: it rejects any
colour pairing that would merge in greyscale or for a colour-blind reader.
"""
# --- NPG / Nature palette (fixed) -------------------------------------------
NPG = {"red": "#E64B35", "cyan": "#4DBBD5", "teal": "#00A087",
       "navy": "#3C5488", "salmon": "#F39B7F", "slate": "#8491B4",
       "mint": "#91D1C2", "crimson": "#DC0000", "brown": "#7E6148",
       "tan": "#B09C85"}

# --- MEANING table: FILL THIS PER PAPER -------------------------------------
# Every semantic role gets ONE hex, chosen so roles that ever share a panel are
# separable in luminance (the self-test enforces it). Keep the comment naming
# what each role means in THIS paper. Example roles shown; rename/extend freely.
C = {
    # MEANING for the sniff-clamp paper. One colour = one concept, every panel.
    #
    #   exc    excitation of preBotC (the 625 nm red LED)
    #   inh    inhibition of preBotC (the 455 nm blue LED)
    #   ctrl   the no-light (0 Hz) trials of the same session, and null/chance
    #   ink    text, axes, medians
    #
    # Cagatay, 2026-12-06: use the HISTORICAL optogenetic code - blue for
    # excitation, orange for inhibition - NOT the wavelength. BiPOLES inverts the
    # usual mapping (red light excites, blue light inhibits), so every legend must
    # name the wavelength beside the colour or a reader will read blue as 455 nm.
    "exc":   NPG["navy"],    # excitation, 625 nm                   lum 0.09
    "inh":   NPG["red"],     # inhibition, 455 nm                   lum 0.27
    "ctrl":  "#BDBDBD",      # 0 Hz trials, chance, neutral guides
    "ink":   "#1A1A1A",      # text, axes, medians
    # a two-level contrast within ONE quantity: one hue, two lightnesses
    "pair_dark":  NPG["navy"],
    "pair_light": NPG["slate"],
}

# Pairs that ever share a panel and so MUST be tellable apart. Add yours; do NOT
# list pairs that never co-occur (e.g. truth vs a cool alt) — only real conflicts.
# the role pairs that actually share a panel in this paper
MUST_DIFFER = [("exc", "inh"), ("exc", "ctrl"), ("inh", "ctrl"),
               ("pair_dark", "pair_light")]

# Where shape separates items instead of colour (e.g. cell types). Markers, not hues.
# mice are shape-separable, so they are never separated by colour
MARKER = {"mouse1": "o", "mouse2": "s"}

# --- font sizes (aon_pir_rev: fontsize 8, LabelMult 1.2, TitleMult 1.0) ------
BASE_FS, LABEL_FS, TITLE_FS = 8.0, 8.0 * 1.2, 8.0 * 1.0

# --- figure widths ----------------------------------------------------------
MM = 1 / 25.4            # mm -> inch, for figsize
SINGLE_MM, DOUBLE_MM = 89, 183          # Nature single / double column


def style(ax, *, left=True, bottom=True):
    """box off, ticks out and long, base font, ink spines — call on every axis."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(direction="out", length=4.0, width=0.8,
                   labelsize=BASE_FS, color=C["ink"])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.8)
        ax.spines[sp].set_color(C["ink"])
    ax.xaxis.label.set_size(LABEL_FS)
    ax.yaxis.label.set_size(LABEL_FS)
    ax.title.set_size(TITLE_FS)
    return ax


def panel(ax, letter, text="", pad=0.0):
    """Bold lowercase panel letter plus its sentence, top-left — one place for all."""
    ax.set_title(f"{letter}   {text}".rstrip(), loc="left", fontsize=TITLE_FS,
                 fontweight="bold", pad=4 + pad)
    return ax


def apply_rc(plt):
    """Set the rcParams this style needs. Call once at the top of a figure script."""
    plt.rcParams.update({
        "font.size": BASE_FS, "axes.labelsize": LABEL_FS, "axes.titlesize": TITLE_FS,
        "xtick.labelsize": BASE_FS, "ytick.labelsize": BASE_FS,
        "legend.fontsize": BASE_FS * 0.85, "axes.linewidth": 0.8,
        "lines.linewidth": 1.0, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 600, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def figsize(width_mm, height_mm):
    """A Nature-width figure size in inches: figsize(SINGLE_MM, 60)."""
    return (width_mm * MM, height_mm * MM)


# --- self-test: colours that share a panel must survive greyscale / CVD ------
def _luminance(hexcol):
    r, g, b = (int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5))
    f = lambda c: c / 12.92 if c <= .03928 else ((c + .055) / 1.055) ** 2.4
    return .2126 * f(r) + .7152 * f(g) + .0722 * f(b)


def _contrast(a, b):
    la, lb = _luminance(a), _luminance(b)
    return (max(la, lb) + .05) / (min(la, lb) + .05)


def selftest():
    if MUST_DIFFER:
        worst = min((_contrast(C[a], C[b]), a, b) for a, b in MUST_DIFFER)
        assert worst[0] >= 1.25, f"{worst[1]} vs {worst[2]} too close: {worst[0]:.2f}"
    for k, v in C.items():                       # every colour reads on white
        assert _contrast(v, "#FFFFFF") >= 1.7, f"{k} invisible on white"
    sem = {k: v for k, v in C.items() if not k.startswith("pair_")}
    assert len(set(sem.values())) == len(sem), "a colour means two things"
    print(f"paper_style OK: {len(sem)} semantic colours"
          + (f", weakest contrast {worst[0]:.2f} ({worst[1]} vs {worst[2]})"
             if MUST_DIFFER else ""))


if __name__ == "__main__":
    selftest()
