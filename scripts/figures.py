#!/usr/bin/env python3
"""Build the thesis figures from results/*.json into thesis/figures/.

    .venv/bin/python scripts/figures.py            # all of them
    .venv/bin/python scripts/figures.py crossover  # just one
    HGC_FIGURE_DIR=DIR .venv/bin/python scripts/figures.py   # write to DIR instead

Every number is read from a results file or carried as a clearly-marked
constant with its provenance. Nothing is retyped from a note without saying
so.

Needs the `figures` extra (matplotlib), XeLaTeX and Times New Roman, since
the figures follow the XJTU submission typography. With
HGC_FIGURE_TYPEFACE=latin-modern they need pdfLaTeX and Latin Modern instead --
see scripts/figstyle.py.
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import (  # noqa: E402
    ARMS, CON, DEL, FLOORC, INK, INK2, INK3, MIX, RULE, TEXTWIDTH,
    as_percent, band, fit_cell, save, save_panels, series_line, tidy, use_style,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGDIR = Path(os.environ.get("HGC_FIGURE_DIR") or ROOT / "thesis" / "figures")

REDDIT_EDGES = 57307946
REDDIT_MEMORY_FLOOR = 0.5034   # measured, results/mem_uncompressed_reddit.json


def load(name):
    p = RESULTS / f"{name}.json"
    if not p.exists():
        sys.exit(f"FATAL: missing {p}\n  results/ is gitignored -- run the sweep first.")
    d = json.loads(p.read_text())
    rows = next(v for v in d.values() if isinstance(v, list) and v and isinstance(v[0], dict))
    return rows, d


def grouped(rows, key, value, where=lambda r: True):
    g = defaultdict(list)
    for r in rows:
        if where(r):
            g[key(r)].append(value(r))
    return {k: st.mean(v) for k, v in g.items()}



# ── the four measured-budget graphs, every arm against budget ─────────────
#: Reddit's comparison block ran on the RTX 3090, whose memory floor is 0.5041
#: (thesis tab:floors caption); the 0.5034 above is the RTX 4060's.
REDDIT_MEMORY_FLOOR_3090 = 0.5041
#: ogbn-arxiv's measured runtime floor at depth 2, both endpoints in one
#: session (results/floor_arxiv_fwd, floor_arxiv_rev).
ARXIV_RUNTIME_FLOOR = 0.7343

#: (canonical arm, colour, line style, legend label), drawn in this order.
COMPARISON_ARMS = [
    ("ER", DEL, "-", "ER"),
    ("random deletion", DEL, "--", "random deletion"),
    ("random matching", CON, (0, (5, 1.6, 1.2, 1.6)), "random matching"),
    ("Ward-4", CON, ":", "Ward-4"),
    ("LV", CON, "--", "LV"),
    ("JC", CON, "-", "JC"),
    ("Ward-4 + ER", MIX, ":", "Ward-4 + ER"),
    ("LV + ER", MIX, "--", "LV + ER"),
    ("JC + ER", MIX, "-", "JC + ER"),
]
COMPARISON_PANELS = [("reddit", "Reddit, peak memory"), ("arxiv", "ogbn-arxiv, step time"),
                     ("reddit2", "Reddit2, peak memory"), ("flickr", "Flickr, step time")]


def comparison_data():
    """Per graph: every arm's cell means, each budget's place q above the floor,
    the uncompressed anchor and the arm Ours is. Read from the journals through
    the per-graph table scripts, so the figure cannot show a cell the
    appendix tables do not."""
    import statistics
    import comparison_table as ct
    import new_datasets_table as nt
    from policy_shortfall import OURS, load_graphs
    from score_predictions import RESULTS as LADDERS, ladder

    floors = {"reddit": REDDIT_MEMORY_FLOOR_3090, "arxiv": ARXIV_RUNTIME_FLOOR}
    anchors = {"reddit": ct.reference()["mean"], "arxiv": ct.reference_arxiv()["mean"]}
    out = {}
    for g, data in load_graphs().items():
        budgets = sorted({b for cells in data["means"].values() for b in cells})
        if g in floors:
            q = {b: (b - floors[g]) / (1 - floors[g]) for b in budgets}
        else:
            lad = ladder(LADDERS, g, nt.field(g))
            q, anchors[g] = lad["q"], statistics.mean(lad["anchor"].values())
        out[g] = {"means": data["means"], "q": q, "anchor": anchors[g],
                  "ours": OURS["Ours, as committed"][g]}
    return out


def fig_comparison(data=None):
    """Every arm against budget on the four graphs with a measured budget.

    The x-axis is each budget's place in its graph's contested interval,
    q = (b - floor) / (1 - floor), on a log scale, so the near-floor rungs are
    spread out rather than crowded against the floor and the four panels share
    one axis. Ours is the wide grey band under the arm it is on that graph.
    Each panel is saved as its own subfigure, with the legend as a strip.
    """
    data = comparison_data() if data is None else data
    use_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 6.6))
    for ax, (g, title) in zip(axes.flat, COMPARISON_PANELS):
        d = data[g]
        bs = sorted(d["q"], key=lambda b: d["q"][b], reverse=True)
        x = [d["q"][b] for b in bs]
        ours = d["means"][d["ours"]]
        ax.plot(x, [ours[b] for b in bs], "-", color=INK, lw=6.5, alpha=0.16,
                solid_capstyle="round", zorder=2)
        for arm, colour, style, _ in COMPARISON_ARMS:
            ys = [d["means"][arm][b] for b in bs]
            ax.plot(x, ys, linestyle=style, color=colour, lw=1.3, zorder=3)
            ax.plot(x, ys, "o", color=colour, ms=2.6, zorder=4)
        ax.axhline(d["anchor"], color=INK3, lw=0.7, ls=(0, (1, 2)), zorder=1)
        # Clip below the lowest contraction or mixture cell: the deletion arms
        # that fall further leave the panel, and the appendix tables carry them.
        kept = [d["means"][a][b] for a, c, _, _ in COMPARISON_ARMS if c != DEL for b in bs]
        top = max(max(kept), d["anchor"])
        low = min(kept)
        pad = 0.06 * (top - low)
        ax.set_ylim(low - 4 * pad, top + 4 * pad)
        ax.set_xscale("log")
        ticks = [t for t in (0.8, 0.4, 0.2, 0.1, 0.03, 0.01) if t >= min(x) / 1.4]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(1.0, min(x) / 1.4)
        ax.set_xlabel(r"$q = (b - b_{\min}) / (1 - b_{\min})$", labelpad=4)
        ax.set_ylabel(r"test accuracy   (\%)", labelpad=6)
        # Right-hand end: on ogbn-arxiv the loosest cells lie above the anchor.
        ax.annotate("uncompressed", xy=(min(x) / 1.4, d["anchor"]), xytext=(-1, 3.5),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=7.2, color=INK2, zorder=2.5,
                    bbox=dict(fc="white", ec="none", pad=0.6))
        tidy(ax)
    # One legend column per family, Ours first; blank slots keep the columns
    # aligned, since matplotlib fills a legend column by column.
    line = {arm: plt.Line2D([], [], color=c, ls=st_, lw=1.3, marker="o", ms=2.6, label=lab)
            for arm, c, st_, lab in COMPARISON_ARMS}
    blank = plt.Line2D([], [], color="none", label=" ")
    handles = [plt.Line2D([], [], color=INK, lw=6.5, alpha=0.16, label=r"Ours"), blank, blank, blank,
               line["ER"], line["random deletion"], blank, blank,
               line["JC"], line["LV"], line["Ward-4"], line["random matching"],
               line["JC + ER"], line["LV + ER"], line["Ward-4 + ER"], blank]
    legend = fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                        bbox_to_anchor=(0.5, 0.0), handlelength=2.6, columnspacing=2.2)
    fig.tight_layout(h_pad=2.4, w_pad=3.0, rect=(0, 0.15, 1, 1))
    return save_panels(fig, FIGDIR / "comparison", [axes[0], axes[1]], strip=legend)[0]

# ═════════════════════════════════════════════════════════════════════════
def journal(stem, where=lambda r: True):
    """Accuracy-bearing, error-free rows of a journal (results/STEM.jsonl)."""
    p = RESULTS / f"{stem}.jsonl"
    if not p.exists():
        sys.exit(f"FATAL: missing {p}\n  results/ is gitignored -- fetch the journal first.")
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error") and "test_deployed" in r and where(r):
                out.append(r)
    return out


#: The memory-budget crossing ladder, one platform (RTX 3090), 1500/100, `tight`,
#: ten paired seeds a cell. Each arm is assembled from the journals that ran it;
#: where two journals share a rung, the first listed is read (the crossing
#: journal reproduces the 0.52 and 0.51 mixture cells of the ladder to the
#: digit). Pure deletion consults no matching, so the shipped-cap crossing
#: ladder's mix-0 rows are the cap-4 ladder's pure-deletion arm.
CROSSING_ARMS = [
    ("er", [("deletion_res_3090", lambda r: r["mix"] == 0),
            ("crossing_reddit_long_3090", lambda r: r["mix"] == 0),
            ("crossing_reddit_memory_3090", lambda r: r["mix"] == 0)]),
    ("redundancy", [("ladder_reddit_memory_3090", lambda r: r["mix"] == 0)]),
    ("mixture", [("ladder_cap4_res_mix05_3090", lambda r: True),
                 ("crossing_cap4_3090", lambda r: r["mix"] == 0.5)]),
    ("contraction", [("cap4_reddit_memory_3090", lambda r: True),
                     ("crossing_cap4_3090", lambda r: r["mix"] == 1.0)]),
]


def fig_crossover():
    """Every sparsifier collapses near the memory floor; a good one much later.

    Reddit, peak-memory budget, GCN depth 2. Effective-resistance deletion, Ward
    at cluster cap 4 and their even mixture are the ladder of the crossing;
    redundancy deletion, a weaker sampler whose crossover sits wider, is kept
    as a reference line. Below: the share of nodes in the largest connected
    component, the mechanism.
    """
    arms, floor = {}, set()
    for name, sources in CROSSING_ARMS:
        cells = {}
        for stem, where in sources:
            by = defaultdict(list)
            for r in journal(stem, where):
                by[r["budget_ratio"]].append(r)
                floor.add(round(r["floor"], 6))
            for b, rs in by.items():
                cells.setdefault(b, rs)
        bad = {b: len(v) for b, v in cells.items() if sorted(r["seed"] for r in v) != list(range(10))}
        if bad:
            sys.exit(f"FATAL: {name} lacks ten paired seeds at {bad}")
        arms[name] = {b: (st.mean(r["test_deployed"] for r in v),
                          st.mean(r["largest_fraction"] for r in v)) for b, v in cells.items()}
    if len(floor) != 1:
        sys.exit(f"FATAL: the arms carry different floors {floor}")
    floor = floor.pop()
    anchor = st.mean(r["test_deployed"] for r in journal("uncompressed_reddit_3090"))

    budgets = sorted(arms["er"], reverse=True)
    # The x-axis is each rung's place above the floor, q = (b - floor) / (1 - floor),
    # on a log scale as in fig_comparison, so the eight near-floor rungs are
    # spread by how close they really are rather than spaced evenly.
    xi = {b: (b - floor) / (1 - floor) for b in budgets}
    qmin = min(xi.values())
    style = {"er": (DEL, "-", 1.8, 4.2), "redundancy": (DEL, (0, (3, 2)), 1.1, 3.0),
             "mixture": (MIX, "-", 1.8, 4.2), "contraction": (CON, "-", 1.8, 4.2)}

    def draw(a, name, which, **kw):
        c, ls, lw, ms = style[name]
        bs = sorted(arms[name], reverse=True)
        x, y = [xi[b] for b in bs], [arms[name][b][which] for b in bs]
        a.plot(x, y, ls=ls, color=c, lw=lw, zorder=3, solid_capstyle="round")
        a.plot(x, y, "o", color=c, ms=ms, zorder=4, markeredgecolor="white",
               markeredgewidth=0.8)
        return x, y

    use_style()
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(TEXTWIDTH, 5.6), sharex=True,
        gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.42))
    for a in (ax, bx):
        a.set_xscale("log")

    ax.set_ylim(0.585, 0.972)
    ax.axhline(anchor, color=INK3, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.annotate(rf"uncompressed {100 * anchor:.2f}", xy=(qmin / 1.45, anchor),
                xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
                fontsize=7.2, color=INK3)
    for name in ("redundancy", "contraction", "mixture", "er"):
        draw(ax, name, 0)
    lab = dict(fontsize=7.8, textcoords="offset points")
    ax.annotate("effective-resistance deletion", xy=(xi[0.505], arms["er"][0.505][0]),
                xytext=(-7, -1), ha="right", va="center", color=DEL, **lab)
    ax.annotate("redundancy deletion", xy=(xi[0.51], arms["redundancy"][0.51][0]),
                xytext=(-7, -1), ha="right", va="center", color=DEL, **lab)
    # Both labels go near the floor, where deletion has already fallen away:
    # the mixture's above its line, contraction's below its own.
    ax.annotate(r"even mixture, $\mu = 0.5$", xy=(xi[0.506], arms["mixture"][0.506][0]),
                xytext=(0, 3), ha="center", va="bottom", color=MIX, **lab)
    ax.annotate("Ward contraction, cap 4", xy=(xi[0.506], arms["contraction"][0.506][0]),
                xytext=(0, -5), ha="center", va="top", color=CON, **lab)
    lo, hi = arms["er"][0.505][0], arms["mixture"][0.505][0]
    xg = xi[0.505] * 0.80
    ax.annotate("", xy=(xg, hi), xytext=(xg, lo),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
    ax.annotate(rf"\textbf{{+{100 * (hi - lo):.1f} pts}}", xy=(xg, (lo + hi) / 2 + 0.03),
                xytext=(-4, 0), textcoords="offset points",
                ha="right", va="center", fontsize=7.6, color=INK)
    band(ax, xi[0.515], xi[0.5125])
    as_percent(ax)
    ax.set_ylabel(r"test accuracy   (\%)", labelpad=6)
    tidy(ax)

    for name in ("redundancy", "er", "mixture"):
        draw(bx, name, 1)
    bx.annotate("mixture and contraction: one component at every rung", xy=(0.85, 1.0),
                xytext=(0, 4), ha="left", va="bottom", color=MIX, **lab)
    bx.set_ylim(-0.06, 1.24)
    bx.set_yticks([0, 0.5, 1.0])
    as_percent(bx)
    bx.set_ylabel("largest component\n(\\% of nodes)", labelpad=6)
    band(bx, xi[0.515], xi[0.5125], "sign\nchanges", 0.40)
    tidy(bx)

    ticks = [t for t in (0.8, 0.4, 0.2, 0.1, 0.03, 0.01, 0.003) if t >= qmin / 1.4]
    for a in (ax, bx):
        a.set_xlim(1.0, qmin / 1.5)
        a.set_xticks(ticks)
        a.set_xticklabels([f"{t:g}" for t in ticks])
        a.tick_params(labelbottom=True)
        a.minorticks_off()
    # The budgets the text names, on the same scale along the top.
    top = ax.secondary_xaxis("top", functions=(lambda q: floor + (1 - floor) * q,
                                               lambda b: (b - floor) / (1 - floor)))
    marks = [0.90, 0.70, 0.60, 0.56, 0.52, 0.51, 0.505]
    top.set_xticks(marks)
    top.set_xticklabels([f"{m:g}" for m in marks], fontsize=7.2, color=INK2)
    top.tick_params(length=2.5, color=INK3, pad=2)
    top.minorticks_off()
    for side in top.spines.values():
        side.set_visible(False)
    top.set_xlabel("peak-memory budget", fontsize=8, color=INK2, labelpad=5)
    for a in (ax, bx):
        a.set_xlabel(rf"$q = (b - b_{{\min}}) / (1 - b_{{\min}})$,   $b_{{\min}} = {floor:.4f}$",
                     labelpad=4)
    return save_panels(fig, FIGDIR / "memory_crossover", [[ax], [bx]])[0]


# ═════════════════════════════════════════════════════════════════════════
def fig_reversal():
    """The downstream verdict flips between datasets at matched runtime."""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.0))
    panels = [
        ("ogbn-arxiv", "gnn_arxiv_headline", (0.565, 0.712), "contraction wins"),
        ("Reddit", "gnn_reddit_runtime", (0.805, 0.962), "deletion wins"),
    ]
    for ax, (title, fname, ylim, verdict) in zip(axes, panels):
        rows, _ = load(fname)
        rows = [r for r in rows if r["matching"] == "ward"]
        budgets = sorted({r["budget_ratio"] for r in rows}, reverse=True)
        acc = grouped(rows, lambda r: (r["budget_ratio"], r["mix"]),
                      lambda r: r["test_deployed"])
        mixes = [0.0, 0.5, 1.0]
        for b, style in zip(budgets, ["-", "--", ":"]):
            ax.plot(mixes, [acc[(b, m)] for m in mixes], style, color=INK3,
                    lw=1.0, zorder=2)
        for m, c, _ in ARMS:
            ax.plot([m] * len(budgets), [acc[(b, m)] for b in budgets], "o",
                    color=c, ms=5.0, zorder=4,
                    markeredgecolor="white", markeredgewidth=0.9)
        for b in budgets:
            ax.annotate(f"{b:.2f}", xy=(1.0, acc[(b, 1.0)]), xytext=(6, 0),
                        textcoords="offset points", ha="left", va="center",
                        fontsize=7.2, color=INK2)
        ax.set_xlim(-0.16, 1.30)
        ax.set_ylim(*ylim)
        ax.set_xticks(mixes)
        ax.set_xticklabels(["0\ndeletion", "0.5\nmixture", "1\ncontraction"])
        as_percent(ax)
        ax.set_xlabel(r"share $\mu$ of the saving delivered by contraction", labelpad=4)
        ax.set_ylabel(r"test accuracy   (\%)", labelpad=6)
        tidy(ax)
    fig.tight_layout(w_pad=3.0)
    return save_panels(fig, FIGDIR / "reversal", [axes])[0]


# ═════════════════════════════════════════════════════════════════════════
#: The cap-4 arms of the two comparison blocks, by share. Where two journals
#: hold a rung, the first listed is read.
TWO_BRANCH_ARMS = {
    "reddit": {
        0.0: [("deletion_res_3090", lambda r: r["mix"] == 0 and r["deletion"] == "resistance"),
              ("crossing_reddit_long_3090", lambda r: r["mix"] == 0 and r["deletion"] == "resistance")],
        0.5: [("ladder_cap4_res_mix05_3090", lambda r: True),
              ("crossing_cap4_3090", lambda r: r["mix"] == 0.5)],
        1.0: [("cap4_reddit_memory_3090", lambda r: True)],
    },
    "arxiv": {
        0.0: [("comparison_arxiv_deletion", lambda r: r["mix"] == 0 and r["deletion"] == "resistance")],
        0.5: [("comparison_arxiv_ward", lambda r: r["mix"] == 0.5 and r.get("size_cap") == 4)],
        1.0: [("comparison_arxiv_ward", lambda r: r["mix"] == 1.0 and r.get("size_cap") == 4)],
    },
}
TWO_BRANCH_BUDGETS = {"reddit": (0.90, 0.80, 0.70, 0.60, 0.56, 0.52, 0.51),
                      "arxiv": (0.95, 0.90, 0.85, 0.80, 0.76)}
#: The ceiling branch's slack on the training-split ceiling, fitted on the
#: shipped-cap pure-contraction ladder alone (scripts/two_branch_fit.py, "THE
#: CEILING BRANCH UNDER THE RETUNED CLUSTER-SIZE CAP"). The cap-4 ceilings were
#: published as a dry run before those arms trained, so on Reddit's pure
#: contraction the line is a prediction.
S_SHIPPED_TRAIN = 0.0493


def fig_two_branch():
    """Achieved accuracy against the partition's training ceiling, at cap 4."""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.0))
    shares = [(0.0, DEL, "o", "pure deletion"), (0.5, MIX, "D", r"even mixture"),
              (1.0, CON, "s", "pure contraction")]
    lims = {"reddit": (0.875, 0.962), "arxiv": (0.54, 1.005)}
    titles = {"reddit": "Reddit, peak memory", "arxiv": "ogbn-arxiv, step time"}
    for ax, g in zip(axes, ("reddit", "arxiv")):
        cells = {}
        for mu, sources in TWO_BRANCH_ARMS[g].items():
            got = {}
            for stem, where in sources:
                by = defaultdict(list)
                for r in journal(stem, where):
                    b = round(r["budget_ratio"], 4)
                    if b in TWO_BRANCH_BUDGETS[g]:
                        by[b].append(r)
                for b, rs in by.items():
                    got.setdefault(b, rs)
            missing = set(TWO_BRANCH_BUDGETS[g]) - set(got)
            if missing:
                sys.exit(f"FATAL: {g} mu={mu} lacks budgets {sorted(missing)}")
            cells[mu] = [(st.mean(r["ceiling_train"] for r in rs),
                          st.mean(r["test_deployed"] for r in rs)) for rs in got.values()]

        x0, x1 = 0.94, 1.004
        ax.plot((x0, x1), (x0, x1), "-", color=INK3, lw=0.8, zorder=1)
        ax.plot((x0, x1), (x0 - S_SHIPPED_TRAIN, x1 - S_SHIPPED_TRAIN), "--",
                color=INK, lw=1.2, zorder=2)
        for mu, colour, marker, label in shares:
            pts = cells[mu]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker, color=colour,
                    ms=4.8 if marker != "D" else 4.2, ls="none", zorder=5,
                    markeredgecolor="white", markeredgewidth=0.8, label=label)
        ax.set_xlim(x0, x1)
        ax.set_ylim(*lims[g])
        as_percent(ax); as_percent(ax, "x")
        ax.set_xlabel(r"training-split ceiling $C_{\mathrm{tr}}$   (\%)", labelpad=4)
        ax.set_ylabel(r"achieved test accuracy   (\%)", labelpad=6)
        tidy(ax, grid="both")
    lab = dict(fontsize=7.4, textcoords="offset points")
    axes[0].text(0.9418, 0.9335, rf"$A = C_{{\mathrm{{tr}}}} - {100 * S_SHIPPED_TRAIN:.2f}$",
                 ha="left", va="center", fontsize=7.4, color=INK)
    axes[0].text(0.9632, 0.9565, "achieved $=$ ceiling", ha="left", va="center",
                 fontsize=7.4, color=INK3)
    axes[1].text(0.9418, 0.983, "achieved $=$ ceiling", ha="left", va="center",
                 fontsize=7.4, color=INK3)
    axes[1].annotate(rf"$A = C_{{\mathrm{{tr}}}} - {100 * S_SHIPPED_TRAIN:.2f}$",
                     xy=(0.945, 0.945 - S_SHIPPED_TRAIN), xytext=(2, -4),
                     ha="left", va="top", color=INK, **lab)
    leg = axes[1].legend(loc="lower left", frameon=False, handletextpad=0.4,
                         borderaxespad=0.3, labelspacing=0.4)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout(w_pad=3.0)
    return save_panels(fig, FIGDIR / "two_branch", [axes])[0]


# ═════════════════════════════════════════════════════════════════════════
def fig_depth():
    """Contraction's propagation error decays with depth; deletion's compounds."""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.75), sharey=True)
    axes[1].tick_params(labelleft=True)
    values = []
    for ax, (title, fname, budget) in zip(axes, [
            ("ogbn-arxiv", "phase1_arxiv_mass", 0.6),
            ("Reddit", "phase1_reddit_mass", 0.5)]):
        rows, _ = load(fname)
        rows = [r for r in rows if r["reached"] and r["matching"] == "ward"
                and abs(r["budget_ratio"] - budget) < 1e-9]
        for mix, c, lab in ARMS:
            sel = [r for r in rows if r["mix"] == mix]
            if not sel:
                continue
            depths = list(range(1, 9))
            y = [st.mean(next(e for e in r["depth"]["degree"] if e["depth"] == k)
                         ["propagation_error"] for r in sel) for k in depths]
            values.extend(y)
            series_line(ax, depths, y, c, lw=1.6, ms=3.4)
            ax.annotate(lab, xy=(8, y[-1]), xytext=(-2, {0.0: 10, 0.5: 10, 1.0: -11}[mix]),
                        textcoords="offset points", ha="right", va="center",
                        fontsize=7.6, color=c)
        ax.set_yscale("log")
        ax.set_xlim(0.6, 8.4)
        ax.set_xticks(depths)
        ax.set_xlabel("propagation depth $k$", labelpad=5)
        ax.set_ylabel("relative propagation error", labelpad=6)
        tidy(ax)
        ax.grid(axis="y", which="minor", color=RULE, lw=0.3, alpha=0.6)
        ax.tick_params(axis="y", which="minor", length=0)
    # Common limits include all depths on both graphs and leave room for the
    # direct labels. A fixed upper limit hid the last Reddit deletion points.
    axes[0].set_ylim(min(values) / 1.8, max(values) * 1.8)
    fig.tight_layout(w_pad=3.0)
    return save_panels(fig, FIGDIR / "depth_curves", [axes])[0]


# ═════════════════════════════════════════════════════════════════════════
def fig_floors():
    """Pure deletion's minimum reachable budget differs between runtime and memory."""
    # Both columns are measured end to end, by different routes:
    #
    #   memory  -- both endpoints, one session each:
    #              0.9735 = 1021.0 / 1048.8 MB, 0.9871 = 2157.588 / 2185.791 MB
    #              (floor_arxiv_fwd.json), 0.5034 = 1396.58 / 2774.04 MB.
    #   runtime -- ogbn-arxiv from floor_arxiv_{fwd,rev}.json, both endpoints
    #              in one session and reproduced with the budget order
    #              reversed; Reddit from mem_uncompressed_reddit.json. The
    #              forward-layer PREDICTIONS 0.574, 0.613 and 0.032 understate
    #              the arxiv floor by 16 points.
    #
    # See scripts/calibrate_runtime.py. Keep the fourth field: it marks a value
    # as predicted rather than measured, and something will need it again.
    conf = [("ogbn-arxiv\nGCN depth 2", 13.7, 0.7343, 0.9735, False),
            ("ogbn-arxiv\nGCN depth 4", 13.7, 0.7656, 0.9871, False),
            ("Reddit\nGCN depth 2", 492, 0.0666, 0.5034, False)]
    use_style()
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.45))
    y = list(range(len(conf)))[::-1]
    for yi, (lab, deg, rt, mem, predicted) in zip(y, conf):
        ax.plot([rt, mem], [yi, yi], "-", color=INK3, lw=1.0, zorder=2)
        # Hollow marker where the runtime floor is a model prediction rather
        # than a measurement, so the distinction survives into the page.
        ax.plot([rt], [yi], "o", ms=6.0, zorder=4,
                color="white" if predicted else MIX,
                markeredgecolor=MIX, markeredgewidth=1.2 if predicted else 0.9)
        ax.plot([mem], [yi], "o", color=FLOORC, ms=6.0, zorder=4,
                markeredgecolor="white", markeredgewidth=0.9)
        ax.annotate(f"{rt:.3f}" + (r"$^{*}$" if predicted else ""),
                    xy=(rt, yi), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=7.4, color=MIX)
        ax.annotate(f"{mem:.4f}", xy=(mem, yi), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=7.4, color=FLOORC)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{c[0]}\navg degree {c[1]:g}" for c in conf], fontsize=8)
    ax.set_ylim(-0.6, len(conf) - 0.35)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel(r"minimum reachable budget $b_{\min}$ of pure deletion"
                  "   (fraction of uncompressed)", labelpad=6)
    ax.annotate(r"\textbf{runtime}", xy=(0.10, len(conf) - 0.52), color=MIX,
                fontsize=8, ha="left")
    ax.annotate(r"\textbf{memory}", xy=(0.80, len(conf) - 0.52), color=FLOORC,
                fontsize=8, ha="left")
    tidy(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    return save(fig, FIGDIR / "eligibility_floors")


# ═════════════════════════════════════════════════════════════════════════
#: Ceiling steering at both cluster-size caps (tab:steering): steered and
#: unsteered journals, runtime budget at the layer price, 1500/100, ten paired
#: seeds, Ward with `loose` weights. The shipped cap is |V|/12 on each graph.
PURITY_PAIRS = [
    ("Reddit", "shipped", "reddit_steering_cap19413_4060", "reversal_cap19413_reddit", (0.50, 0.30)),
    ("Reddit", "cap 4", "reddit_steering_cap4_4060", "reversal_cap4_reddit", (0.50, 0.30)),
    ("ogbn-arxiv", "shipped", "arxiv_steering_cap14111_4060", "ladder_cap14111_arxiv", (0.80, 0.60)),
    ("ogbn-arxiv", "cap 4", "arxiv_steering_cap4_4060", "ladder_cap4_arxiv", (0.80, 0.60)),
]


def fig_purity():
    """Ceiling steering pays where the ceiling binds, at both caps."""
    cells = {}
    for tag, cap, steered, plain, budgets in PURITY_PAIRS:
        arms = {}
        for stem, weight in ((steered, lambda w: w > 0), (plain, lambda w: w == 0)):
            by = defaultdict(list)
            for r in journal(stem, lambda r: r["matching"] == "ward" and r["mix"] in (0.5, 1.0)
                             and weight(r["impurity_weight"])):
                by[(round(r["budget_ratio"], 2), r["mix"])].append(r)
            arms[stem] = by
        for b in budgets:
            for mu in (1.0, 0.5):
                s_, p_ = arms[steered][(b, mu)], arms[plain][(b, mu)]
                if sorted(r["seed"] for r in s_) != sorted(r["seed"] for r in p_) or len(s_) != 10:
                    sys.exit(f"FATAL: {tag} {cap} {b} {mu} is not ten paired seeds")
                gain = 100 * (st.mean(r["test_deployed"] for r in s_)
                              - st.mean(r["test_deployed"] for r in p_))
                dceil = 100 * (st.mean(r["ceiling_train"] for r in s_)
                               - st.mean(r["ceiling_train"] for r in p_))
                cells[(tag, b, mu, cap)] = (gain, dceil)

    use_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.6))
    configs = sorted({k[:3] for k in cells}, key=lambda k: (k[0] != "Reddit", -k[1], -k[2]))
    shade = {"shipped": INK3, "cap 4": INK}
    y = list(range(len(configs)))[::-1]
    for yi, (tag, b, mu) in zip(y, configs):
        for off, cap in ((0.19, "shipped"), (-0.19, "cap 4")):
            gain = cells[(tag, b, mu, cap)][0]
            ax.plot([0, gain], [yi + off, yi + off], "-", color=shade[cap], lw=3.4,
                    solid_capstyle="butt", zorder=3)
            ax.annotate(f"{gain:+.2f}", xy=(gain, yi + off), xytext=(4, 0),
                        textcoords="offset points", ha="left", va="center",
                        fontsize=6.8, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([rf"{t}" "\n" rf"$b = {b:.2f}$, $\mu = {mu:g}$" for t, b, mu in configs],
                       fontsize=7.2, linespacing=1.1)
    ax.set_xlim(0, 4.9)
    ax.set_ylim(-0.7, len(configs) - 0.3)
    ax.set_xlabel("accuracy gain from ceiling steering   (pts)", labelpad=6)
    tidy(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    names = {"shipped": "shipped cap", "cap 4": "cap 4"}
    handles = [plt.Line2D([], [], color=shade[c], lw=3.4, label=names[c])
               for c in ("shipped", "cap 4")]
    leg = ax.legend(handles=handles, loc="lower right", frameon=False,
                    handlelength=1.4, borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_color(INK2)

    # right: the gain against how far steering moved the training ceiling
    lim = (-0.3, 8.6)
    bx.plot(lim, lim, "-", color=INK3, lw=0.8, zorder=1)
    bx.text(3.9, 4.6, "accuracy gain $=$\nceiling gain", ha="right",
            va="center", fontsize=7.2, color=INK3, linespacing=1.2)
    from matplotlib.legend_handler import HandlerTuple
    entries = []
    for tag, marker in (("Reddit", "o"), ("ogbn-arxiv", "s")):
        pair = []
        for cap in ("shipped", "cap 4"):
            pts = [v for k, v in cells.items() if k[0] == tag and k[3] == cap]
            filled = cap == "cap 4"
            line, = bx.plot([p[1] for p in pts], [p[0] for p in pts], marker, ls="none",
                            ms=5.0, color=INK if filled else "white",
                            markeredgecolor=INK if filled else INK2,
                            markeredgewidth=0.9 if filled else 1.1, zorder=4)
            pair.append(line)
        entries.append((tuple(pair), tag))
    bx.axhline(0, color=INK2, lw=0.8, zorder=2)
    bx.set_xlim(*lim)
    bx.set_ylim(-0.3, 4.9)
    bx.set_xlabel(r"training-ceiling gain $\Delta C_{\mathrm{tr}}$   (pts)", labelpad=6)
    bx.set_ylabel("accuracy gain   (pts)", labelpad=4)
    leg = bx.legend([e[0] for e in entries], [e[1] for e in entries],
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
                    loc="lower right", bbox_to_anchor=(1.0, 0.36), frameon=False,
                    handlelength=2.4, handletextpad=0.5, borderaxespad=0.2,
                    labelspacing=0.45, fontsize=7.4,
                    title="open: shipped cap\nfilled: cap 4", title_fontsize=7.0)
    leg.get_title().set_color(INK3)
    leg._legend_box.align = "left"
    for t in leg.get_texts():
        t.set_color(INK2)
    tidy(bx, grid="both")
    fig.tight_layout(w_pad=3.0)
    fit_cell(fig, ax, 2)
    return save_panels(fig, FIGDIR / "purity", [(ax, bx)])[0]


# ═════════════════════════════════════════════════════════════════════════
def fig_cost_terms():
    """Matched reduction rates are not matched cost, and by how much."""
    # The locally refitted coefficients the sweeps actually priced against,
    # read from a sweep file rather than retyped.
    coef = load("gnn_reddit_runtime")[1]["budget_model"]["coef"]
    a, b, g = coef["E_dout"], coef["V_din_dout"], coef["V_dout"]
    d = 256
    graphs = [("ogbn-arxiv", 13.7, 169343, 1157799),
              ("Reddit", 492, 232965, 57307946)]

    use_style()
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.25))
    # Two segments, not three: the edge term is exactly what deletion can
    # remove; contraction reduces those as well as the node terms.
    parts = [(r"edge terms $2\alpha|E|d$: deletion and contraction", DEL,
              lambda n, m: 2 * a * m * d),
             (r"node terms $|V|d(\beta d + \gamma)$: contraction",
              CON, lambda n, m: b * n * d * d + g * n * d)]
    rows_ = []
    for i, (name, deg, n, m) in enumerate(graphs):
        vals = [f(n, m) for _, _, f in parts]
        total = sum(vals)
        rows_.append(rf"{name}" "\n" rf"$\bar d = {deg:g}$,  {total:.0f} ms")
        left = 0.0
        for (lab, c, _), v in zip(parts, vals):
            share = 100 * v / total
            ax.barh(i, share, left=left, height=0.46, color=c, edgecolor="white",
                    linewidth=1.4, zorder=3, label=lab if i == 0 else None)
            if share > 7:
                ax.annotate(rf"{share:.0f}\%", xy=(left + share / 2, i), ha="center",
                            va="center", fontsize=8, color="white", zorder=5)
            left += share
    ax.set_yticks(range(len(graphs)))
    ax.set_yticklabels(rows_, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.55, len(graphs) - 0.25)
    ax.set_xlabel(rf"share of calibrated layer cost at $d={d}$   (\%)", labelpad=6)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=1,
                    frameon=False, handlelength=1.1, handletextpad=0.6,
                    labelspacing=0.35)
    for t in leg.get_texts():
        t.set_color(INK2)
    tidy(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    return save(fig, FIGDIR / "cost_terms")


# ═════════════════════════════════════════════════════════════════════════
def fig_budget_binding():
    """Every arm reaches the cost it was told to reach, so the match is real.

    An empirical CDF rather than a scatter. 303 configurations that all land on
    zero draw about eight distinguishable marks on a scatter and leave the
    tolerance -- the only quantity worth comparing against -- to the caption.
    A CDF puts every configuration on the page and draws the comparison.
    """
    use_style()
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.6))
    # Both curves solid. A dash pattern on a step function breaks up the
    # risers and treads and makes the step structure harder to read, not
    # easier; the two are separated by lightness and by a marked endpoint
    # instead. Neutral ink rather than the arm palette, as in fig_two_branch:
    # a point here is a whole configuration, not an arm.
    worst = 0.0
    for fname, colour, label, ha in (("phase1_arxiv_mass", INK, "ogbn-arxiv", "left"),
                                     ("phase1_reddit_mass", INK3, "Reddit", "right")):
        vals = sorted(abs(100 * r["cost_error"]) for r in load(fname)[0] if r["reached"])
        worst = max(worst, vals[-1])
        ax.step(vals, [(i + 1) / len(vals) for i in range(len(vals))], "-",
                color=colour, lw=1.7, where="post", zorder=4,
                label=rf"{label}, {len(vals)} configurations")
        # the terminus is the worst miss, which is the number the claim rests on
        ax.plot([vals[-1]], [1.0], "o", color=colour, ms=4.6, zorder=5,
                markeredgecolor="white", markeredgewidth=0.9)
        ax.annotate(rf"{vals[-1]:.3f}\%", xy=(vals[-1], 1.0),
                    xytext=(4 if ha == "left" else -4, 6),
                    textcoords="offset points", ha=ha, va="bottom",
                    fontsize=7.2, color=colour)
    ax.axvline(10, color=FLOORC, lw=1.0, zorder=3)
    ax.axvspan(10, 1e3, color=FLOORC, alpha=0.10, lw=0, zorder=0)
    ax.annotate(r"declared tolerance $\varepsilon = 0.10$" "\n"
                rf"the worst miss is {10/worst:.0f}$\times$ inside it",
                xy=(8.2, 0.52), ha="right", va="center", fontsize=7.6,
                color=FLOORC, linespacing=1.35)
    ax.set_xscale("log")
    ax.set_xlim(1e-8, 3e2)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel(r"$|$achieved $-$ target$|$   (\%, log scale)", labelpad=6)
    ax.set_ylabel("configurations at or\nbelow this miss   (\\%)", labelpad=6)
    leg = ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), frameon=False,
                    handletextpad=0.6, borderaxespad=0.3)
    for t in leg.get_texts():
        t.set_color(INK2)
    tidy(ax)
    ax.tick_params(axis="x", which="minor", length=0)
    return save(fig, FIGDIR / "budget_binding")


# ═════════════════════════════════════════════════════════════════════════
def fig_matchings():
    """Only the certificate-derived score beats the matched-cost random control."""
    rows = [r for r in load("phase1_arxiv_mass")[0]
            if r["reached"] and r["mix"] == 1.0]
    budgets = sorted({r["budget_ratio"] for r in rows}, reverse=True)
    err = grouped(rows, lambda r: (r["budget_ratio"], r["matching"]),
                  lambda r: next(e for e in r["depth"]["degree"]
                                 if e["depth"] == 8)["propagation_error"])

    use_style()
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.75))
    x = list(range(len(budgets)))
    arms = [("ward", CON, "-", "Ward: multi-depth bound score"),
            ("cost", MIX, "-", "cost: the same score at depth 0"),
            ("random", INK, "--", "random: matched-cost control"),
            ("feature", INK3, ":", "feature: raw feature distance")]
    for name, colour, ls, label in arms:
        y = [err[(b, name)] for b in budgets]
        ax.plot(x, y, ls, color=colour, lw=1.7, zorder=3, solid_capstyle="round",
                label=label)
        ax.plot(x, y, "o", color=colour, ms=4.0, zorder=4,
                markeredgecolor="white", markeredgewidth=0.9)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b:.2f}" for b in budgets])
    ax.set_xlim(-0.25, len(budgets) - 0.75)
    ax.set_xlabel("budget   (fraction of uncompressed)", labelpad=6)
    ax.set_ylabel("relative propagation error\nat depth 8", labelpad=6)
    leg = ax.legend(loc="lower right", frameon=False, handletextpad=0.6,
                    borderaxespad=0.4, labelspacing=0.45)
    for t in leg.get_texts():
        t.set_color(INK2)
    tidy(ax)
    ax.tick_params(axis="y", which="minor", length=0)
    return save(fig, FIGDIR / "matchings")


# ═════════════════════════════════════════════════════════════════════════
def fig_geometry():
    """Aligned geometry is monotone toward contraction; raw rank is not."""
    rows = [r for r in load("phase1_arxiv_mass")[0] if r["reached"]]

    def d8(r, field):
        return next(e for e in r["depth"]["degree"] if e["depth"] == 8)[field]

    use_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.8))

    ward = [r for r in rows if r["matching"] == "ward"]
    cka = grouped(ward, lambda r: (r["budget_ratio"], r["mix"]), lambda r: d8(r, "cka"))
    budgets = sorted({b for b, _ in cka}, reverse=True)
    mixes = sorted({m for _, m in cka})
    for b, ls in zip(budgets, ["-", "--", "-.", ":", (0, (1, 1))]):
        pts = [(m, cka[(b, m)]) for m in mixes if (b, m) in cka]
        # linestyle goes as a keyword: a dash tuple is not a format string.
        ax.plot([p[0] for p in pts], [p[1] for p in pts], linestyle=ls,
                color=INK3, lw=1.0, zorder=2)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=3.8, zorder=4,
                color=INK, markeredgecolor="white", markeredgewidth=0.8)
        ax.annotate(f"{b:.2f}", xy=pts[0], xytext=(-5, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=7.2, color=INK2)
    ax.set_xlim(-0.30, 1.10)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0\ndeletion", "0.5", "1\ncontraction"])
    ax.set_xlabel(r"share $\mu$", labelpad=4)
    ax.set_ylabel("centred linear CKA at depth 8", labelpad=6)
    tidy(ax)

    # the trap: rank inflates exactly as the graph falls apart
    comp = [r["connectivity"]["components"] for r in rows]
    rank = [d8(r, "effective_rank_ratio") for r in rows]
    ckav = [d8(r, "cka") for r in rows]
    sc = bx.scatter(comp, rank, c=ckav, cmap="viridis_r", s=17, zorder=4,
                    linewidths=0.4, edgecolors="white", vmin=0, vmax=1)
    bx.axhline(1.0, color=FLOORC, lw=1.0, ls=(0, (3, 2)), zorder=3)
    bx.annotate("rank matches the original", xy=(1.1e5, 1.0), xytext=(0, -5),
                textcoords="offset points", ha="right", va="top",
                fontsize=7.2, color=FLOORC)
    bx.set_xscale("log")
    bx.set_xlabel("connected components", labelpad=4)
    bx.set_ylabel("effective-rank ratio", labelpad=6)
    cb = fig.colorbar(sc, ax=bx, pad=0.02, fraction=0.055)
    cb.set_label("CKA", fontsize=7.6, color=INK2)
    cb.ax.tick_params(labelsize=7, color=INK3)
    cb.outline.set_visible(False)
    tidy(bx)
    fig.tight_layout(w_pad=3.0)
    return save_panels(fig, FIGDIR / "geometry", [[ax, (bx, cb.ax)]])[0]


FIGURES = {
    "crossover": fig_crossover,
    "reversal": fig_reversal,
    "two-branch": fig_two_branch,
    "depth": fig_depth,
    "floors": fig_floors,
    "purity": fig_purity,
    "cost-terms": fig_cost_terms,
    "budget": fig_budget_binding,
    "matchings": fig_matchings,
    "geometry": fig_geometry,
    "comparison": fig_comparison,
}


def main(argv):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    wanted = argv[1:] or list(FIGURES)
    unknown = [w for w in wanted if w not in FIGURES]
    if unknown:
        sys.exit(f"unknown figure(s): {', '.join(unknown)}\n"
                 f"available: {', '.join(FIGURES)}")
    for name in wanted:
        # HGC_FIGURE_DIR may be relative, or outside the repository.
        out = Path(FIGURES[name]()).resolve()
        print(f"{name:12s} -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main(sys.argv)
