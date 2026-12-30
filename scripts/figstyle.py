"""Shared look for every thesis figure.

One place decides type, palette and the recurring annotations, so the figures
read as one set rather than as five separately-styled plots. Import this, never
re-derive a colour or a font here.

Type follows the document the figures are set in, chosen by the environment
variable ``HGC_FIGURE_TYPEFACE``. ``times`` (the default) is the university
submission: Times New Roman text and Latin/digit maths alphabets, with Latin
Modern mathematical symbols, set by XeLaTeX from the installed fonts.
``latin-modern`` is the public edition: Latin Modern text and maths, set by
pdfLaTeX from the fonts of the TeX distribution.

**Size the figure, not the includegraphics.** Every figure is authored at
exactly ``TEXTWIDTH`` (158 mm), so ``\\includegraphics[width=\\textwidth]`` scales by 1.0
and the point sizes below are the sizes that reach the page. Placing one at
``0.8\\textwidth`` silently shrinks its labels to 7.2pt and breaks the match
with the body text.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox

#: The 210 mm page width minus the submission class's two 26 mm margins.
TEXTWIDTH = 158 / 25.4

# ── palette ──────────────────────────────────────────────────────────────
# The three operation arms. Validated as a categorical triad before use: all
# six checks pass, worst adjacent pair contraction/mixture at dE 19.4 under
# colour-blind simulation and 29.0 in normal vision.
#
# This is deliberately NOT the del/flow/con triad tuned for screens. That one
# fails as a print palette -- its blue reads as grey (chroma 0.083) and sits at
# dE 12.6 from the green in NORMAL vision, below the legibility floor. The
# conventional academic blue/green pairings fail the same check even harder
# (candidates measured at dE 3.4 and 5.9), so the two families are separated by
# hue family rather than by shade.
DEL = "#6E5AA8"   # pure deletion      (edge sparsification)
MIX = "#C9761C"   # mixture            (hybrid allocation)
CON = "#2F8756"   # pure contraction   (node coarsening)

# Ink and furniture. Neutrals carry a slight violet bias so they sit with the
# series rather than against them.
INK = "#14131C"   # primary text
INK2 = "#55536A"  # secondary text, tick labels
INK3 = "#8B89A0"  # axis lines, muted annotation
RULE = "#DCDAE6"  # gridlines
FLOORC = "#A3195B"  # the minimum reachable budget, a constraint, not a series

ARMS = [(0.0, DEL, "pure deletion"),
        (0.5, MIX, "even mixture"),
        (1.0, CON, "pure contraction")]

# ── type ─────────────────────────────────────────────────────────────────
TYPEFACES = {
    "times": {
        "font.serif": ["Times New Roman"],
        "pgf.texsystem": "xelatex",
        "pgf.preamble": (
            r"\usepackage{lmodern}\usepackage{amsmath}\usepackage{mathspec}"
            r"\setallmainfonts{Times New Roman}"
        ),
    },
    "latin-modern": {
        "font.serif": ["Latin Modern Roman"],
        "pgf.texsystem": "pdflatex",
        "pgf.preamble": (
            r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}"
            # The text writes the budget tolerance as \epsilon.
            r"\let\varepsilon\epsilon"
        ),
    },
}


def typeface() -> str:
    """The typeface ``HGC_FIGURE_TYPEFACE`` names; ``times`` when it is unset."""
    name = os.environ.get("HGC_FIGURE_TYPEFACE") or "times"
    if name not in TYPEFACES:
        raise ValueError(f"HGC_FIGURE_TYPEFACE is {name!r}; "
                         f"it must be one of {', '.join(TYPEFACES)}")
    return name


def use_style() -> None:
    """Reset rcParams and apply the house style. Call at the top of a figure."""
    plt.rcParams.update(matplotlib.rcParamsDefault)
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "pgf.rcfonts": False,
        **TYPEFACES[typeface()],
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.edgecolor": INK3,
        "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 0,
        "axes.labelcolor": INK,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def tidy(ax, grid: str = "y") -> None:
    """Recessive furniture: no box, gridlines behind the marks."""
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK3)
    if grid:
        ax.grid(axis=grid, color=RULE, lw=0.5)
        ax.set_axisbelow(True)


def as_percent(ax, axis: str = "y") -> None:
    """Label a 0-1 fraction axis as whole percentage points."""
    fmt = FuncFormatter(lambda v, _: f"{100*v:.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def series_line(ax, x, y, color, lw=1.8, ms=4.2, zorder=3):
    """One arm: a 2px line with white-ringed markers so overlaps stay readable."""
    ax.plot(x, y, "-", color=color, lw=lw, zorder=zorder, solid_capstyle="round")
    ax.plot(x, y, "o", color=color, ms=ms, zorder=zorder + 1,
            markeredgecolor="white", markeredgewidth=0.9)


def floor_wall(ax, xfloor, label=None, labely=None, width=0.42):
    """The minimum reachable budget as a region nothing can enter, not a threshold line.

    Drawn as a hatched wall rather than a rule because the point is that no
    amount of effort reaches past it -- the family is ineligible, not merely
    worse.
    """
    ax.axvspan(xfloor, xfloor + width, facecolor="none", edgecolor=FLOORC,
               hatch="////", lw=0.0, alpha=0.28, zorder=0)
    ax.axvline(xfloor, color=FLOORC, lw=1.0, zorder=1)
    if label:
        ax.annotate(label, xy=(xfloor, labely), xytext=(-4, 0),
                    textcoords="offset points", rotation=90,
                    ha="right", va="top", fontsize=7.2, color=FLOORC)


def band(ax, x0, x1, label=None, labely=None):
    """A shaded interval of the x-axis, for a contested or otherwise notable band."""
    ax.axvspan(x0, x1, color=INK3, alpha=0.10, lw=0, zorder=0)
    if label:
        ax.annotate(label, xy=((x0 + x1) / 2, labely), ha="center", va="top",
                    fontsize=7.2, color=INK2, linespacing=1.3)


def fit_cell(fig, ax, n):
    """Narrow ``ax`` from the right until its panel fits a cell of ``TEXTWIDTH / n``.

    Latin Modern sets wider labels than Times New Roman, so a panel laid out
    for one can overrun its cell in the other. A panel that fits is unchanged.
    """
    pad = plt.rcParams["savefig.pad_inches"]
    for _ in range(20):
        width = ax.get_tightbbox(fig.canvas.get_renderer()).width / fig.dpi
        excess = width + 2 * pad - fig.get_figwidth() / n
        if excess <= 0:
            return
        box = ax.get_position()
        ax.set_position([box.x0, box.y0,
                         box.width - (excess + 0.005) / fig.get_figwidth(), box.height])
    raise ValueError("The panel does not fit its cell")


def save(fig, path):
    """Keep every export at the authored width, with all labels included."""
    path = str(path)
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    pad = plt.rcParams["savefig.pad_inches"]
    width = fig.get_figwidth()
    if tight.width + 2 * pad > width:
        raise ValueError(f"Figure content exceeds its authored width: {path}")
    centre = (tight.x0 + tight.x1) / 2
    bounds = Bbox.from_bounds(
        centre - width / 2, tight.y0 - pad, width, tight.height + 2 * pad
    )
    fig.savefig(path + ".pdf", bbox_inches=bounds)
    fig.savefig(path + ".png", dpi=200, bbox_inches=bounds)
    plt.close(fig)
    return path + ".pdf"


def save_panels(fig, path, rows, strip=None):
    """Save each panel of a laid-out figure as its own file for a subfigure.

    ``rows`` lists the panels row by row; a panel is an Axes or a tuple of
    artists, such as an Axes with its colour bar. Each panel in a row of ``n``
    gets a cell ``TEXTWIDTH / n`` wide, centred on the panel and as tall as
    its row, so the files set side by side at their natural size rebuild the
    figure at the authored width with every point size unchanged. Rows of
    one panel share one horizontal crop, so stacked axes stay aligned. ``strip``
    is an artist saved across the full width, such as a shared legend.
    Writes ``path_a``, ``path_b``, ... in reading order, and ``path_legend``
    for the strip, and returns the PDF paths.
    """
    path = str(path)
    renderer = fig.canvas.get_renderer()
    to_inches = fig.dpi_scale_trans.inverted()
    pad = plt.rcParams["savefig.pad_inches"]
    width = fig.get_figwidth()

    def extent(artists):
        artists = artists if isinstance(artists, tuple) else (artists,)
        boxes = [a.get_tightbbox(renderer) for a in artists]
        return Bbox.union(boxes).transformed(to_inches)

    singles = [extent(row[0]) for row in rows if len(row) == 1]
    shared = (min(b.x0 for b in singles) + max(b.x1 for b in singles)) / 2 if singles else None
    cells = []
    for row in rows:
        boxes = [extent(p) for p in row]
        cell = width / len(row)
        y0 = min(b.y0 for b in boxes) - pad
        y1 = max(b.y1 for b in boxes) + pad
        for i, box in enumerate(boxes):
            if box.width + 2 * pad > cell:
                raise ValueError(f"Panel {i} of {path} exceeds its cell width")
            centre = shared if len(row) == 1 else (box.x0 + box.x1) / 2
            if len(row) == 1 and max(box.x1 - centre, centre - box.x0) + pad > cell / 2:
                raise ValueError(f"Stacked panels of {path} exceed the authored width")
            bounds = Bbox.from_extents(centre - cell / 2, y0, centre + cell / 2, y1)
            for j, other in enumerate(boxes):
                if j != i and (other.x1 > bounds.x0 and other.x0 < bounds.x1):
                    raise ValueError(f"Panel {j} of {path} reaches into the cell of panel {i}")
            cells.append(bounds)
    out = []
    for letter, bounds in zip("abcdefgh", cells):
        stem = f"{path}_{letter}"
        fig.savefig(stem + ".pdf", bbox_inches=bounds)
        fig.savefig(stem + ".png", dpi=200, bbox_inches=bounds)
        out.append(stem + ".pdf")
    if strip is not None:
        box = extent(strip)
        bounds = Bbox.from_extents(
            (box.x0 + box.x1 - width) / 2, box.y0 - pad,
            (box.x0 + box.x1 + width) / 2, box.y1 + pad)
        fig.savefig(path + "_legend.pdf", bbox_inches=bounds)
        fig.savefig(path + "_legend.png", dpi=200, bbox_inches=bounds)
        out.append(path + "_legend.pdf")
    plt.close(fig)
    return out
