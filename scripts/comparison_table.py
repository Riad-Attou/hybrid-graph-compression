"""The method-comparison table: every operator we have trained, at equal peak memory.

One row per memory budget, one column per method, mean +- std over ten paired
seeds, best in bold and second underlined, with an average-rank row. That is
the layout a results slide is expected to have; what makes it this thesis's
table rather than the usual one is that every column is built at the same
*achieved* peak memory, not at the same reduction ratio.

    python scripts/comparison_table.py                  # markdown, main ladder
    python scripts/comparison_table.py --latex          # booktabs, for the thesis
    python scripts/comparison_table.py --ladder floor   # the near-floor rungs
    python scripts/comparison_table.py --budgets 0.90 0.70 0.56 0.52 0.51 0.505 \
        --without JC+ER \
        --json comparison.json                          # a slide's data
    python scripts/comparison_table.py --block arxiv-runtime   # ogbn-arxiv, runtime

Two blocks. `reddit-memory` (the default) is the memory budget on the RTX 3090.
`arxiv-runtime` is the runtime budget on the RTX 4060, every arm built through
the per-arm budget map so it sits at equal MEASURED runtime; there "Ours" is
what was committed before the runs: the allocation rule at the mix its regime
model picks for a fidelity-limited dataset, mu = 1, on the Loukas + resistance
pair -- the same runs as the pure Loukas column, shown twice so the choice is
visible rather than hidden.

Reads journals, not summary JSON, through ``summarise_baselines.load`` so the
old-journal field defaults are filled in exactly one place.

What "ours" means here matters and is the reason for the column order. The
proposed method is the saving-normalised allocation rule (contribution 3), which
is operator-agnostic. Its headline column runs it on two EXTERNAL operators,
Loukas edge-based local variation and fixed-size effective-resistance PPSWOR,
at mix 0.5 -- so it is not our coarsener competing with the literature's, which
it loses to (thesis, tab:external-coarsener). Ward is kept as a column and
labelled for what it is.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarise_baselines import load, paired_t  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"

#: The accuracy every table in the thesis reports: trained on the compressed
#: graph, lifted, evaluated on the original test split.
METRIC = "test_deployed"

#: (short name, family, long label, journal stems, row filter, note)
#: A filter value of ``None`` for ``size_cap_effective`` means the row predates
#: the stamp; those rows are the shipped |V|/12 cap and are matched on the
#: journal they live in rather than on the field.
ARMS = [
    ("Redund.", "deletion", "redundancy-weighted Gumbel top-k deletion",
     ["ladder_reddit_memory_3090"],
     {"matching": "ward", "deletion": "redundancy", "mix": 0.0}, ""),
    # Mix 0 consults no matching, so the filter leaves `matching` out:
    # `deletion_res_3090` (1500/100) ran under `--matchings random`, the older
    # journals under `ward`, and no journal here holds a cell twice.
    ("ER", "deletion", "fixed-size effective-resistance PPSWOR deletion",
     ["deletion_res_3090", "crossing_reddit_long_3090", "crossing_reddit_memory_3090",
      "ladder_reddit_memory_res_3090"],
     {"deletion": "resistance", "mix": 0.0}, ""),
    ("Random", "deletion", "uniform random edge deletion",
     ["deletion_random_3090"],
     {"deletion": "random", "mix": 0.0}, ""),
    ("RandMatch", "contraction", "random-matching control (level-structured), cap 4",
     ["random_matching_cap4_3090"],
     {"matching": "random_matching", "mix": 1.0, "size_cap": 4}, ""),
    # Not trained at 0.90 or 0.70: there heavy-edge holds cmax 2, only its first
    # level runs, and on an unweighted graph that level is the random matching
    # draw for draw. At 0.80, trained by mistake, it built RandMatch's graph at
    # all ten seeds and retrained to -0.01 points (t -1.2).
    ("HeavyEdge", "contraction", "heavy-edge matching (uncapped)",
     ["baselines_heavy_edge_3090"],
     {"matching": "heavy_edge", "mix": 1.0}, "level 1 = RandMatch"),
    ("Ward", "contraction", "multi-depth Ward, shipped cap |V|/12",
     ["ladder_reddit_memory_3090", "crossing_reddit_memory_3090"],
     {"matching": "ward", "mix": 1.0}, ""),
    ("Ward-4", "contraction", "multi-depth Ward, cap 4",
     ["cap4_reddit_memory_3090", "crossing_cap4_3090"],
     {"matching": "ward", "mix": 1.0, "size_cap": 4}, ""),
    ("JC", "contraction", "algebraic-distance (JC) matching (uncapped)",
     ["baselines_jc_3090", "crossing_jc_3090"],
     {"matching": "algebraic_jc", "mix": 1.0}, ""),
    ("Loukas", "contraction", "Loukas edge-based local variation",
     ["baselines_loukas_3090", "crossing_loukas_3090"],
     {"matching": "loukas", "mix": 1.0}, ""),
    ("Ward-4+ER", "hybrid", "allocation rule, Ward cap 4 + ER, mix 0.5",
     ["crossing_cap4_3090", "ladder_cap4_res_mix05_3090"],
     {"matching": "ward", "deletion": "resistance", "mix": 0.5,
      "size_cap": 4}, ""),
    # The rule's replication on a second external pair, trained at the three
    # floor rungs (0.52, 0.51, 0.505), over 0.90-0.56 and on the near-floor
    # ladder. It beats Ours from 0.70 down; Ours was fixed before these runs
    # existed and stays the Loukas pair.
    ("JC+ER", "hybrid", "allocation rule, JC + ER, mix 0.5",
     ["baselines_jc_3090", "baselines_jc_mix05_3090", "crossing_jc_3090"],
     {"matching": "algebraic_jc", "deletion": "resistance", "mix": 0.5},
     "trained after Ours was fixed"),
    ("Ours", "hybrid", "allocation rule, Loukas + ER, mix 0.5",
     ["baselines_loukas_3090", "crossing_loukas_3090"],
     {"matching": "loukas", "deletion": "resistance", "mix": 0.5}, ""),
]

#: The ogbn-arxiv runtime block. One session on the RTX 4060, 1500/100, ten
#: paired seeds, `tight`, every arm through `--budget-map`.
ARXIV_JOURNALS = ["comparison_arxiv_deletion", "comparison_arxiv_ward",
                  "comparison_arxiv_external", "comparison_arxiv_dspar"]
ARXIV_ARMS = [
    ("Redund.", "deletion", "redundancy-weighted Gumbel top-k deletion",
     ARXIV_JOURNALS, {"deletion": "redundancy", "mix": 0.0}, ""),
    ("Random", "deletion", "uniform random edge deletion",
     ARXIV_JOURNALS, {"deletion": "random", "mix": 0.0}, ""),
    ("ER", "deletion", "fixed-size effective-resistance PPSWOR deletion",
     ARXIV_JOURNALS, {"deletion": "resistance", "mix": 0.0}, ""),
    ("DSpar", "deletion", "fixed-size degree-importance PPSWOR (DSpar's weight)",
     ARXIV_JOURNALS, {"deletion": "dspar", "mix": 0.0}, ""),
    ("RandMatch", "contraction", "random-matching control (level-structured)",
     ARXIV_JOURNALS, {"matching": "random_matching", "mix": 1.0}, ""),
    ("Ward-4", "contraction", "multi-depth Ward, cap 4",
     ARXIV_JOURNALS, {"matching": "ward", "mix": 1.0, "size_cap": 4}, ""),
    ("JC", "contraction", "algebraic-distance (JC) matching",
     ARXIV_JOURNALS, {"matching": "algebraic_jc", "mix": 1.0}, ""),
    ("Loukas", "contraction", "Loukas edge-based local variation",
     ARXIV_JOURNALS, {"matching": "loukas", "mix": 1.0}, ""),
    ("Ward-4+ER", "hybrid", "allocation rule, Ward cap 4 + ER, mix 0.5",
     ARXIV_JOURNALS, {"matching": "ward", "mix": 0.5, "size_cap": 4}, ""),
    ("JC+ER", "hybrid", "allocation rule, JC + ER, mix 0.5",
     ARXIV_JOURNALS, {"matching": "algebraic_jc", "mix": 0.5}, ""),
    ("Loukas+ER", "hybrid", "allocation rule, Loukas + ER, fixed mix 0.5",
     ARXIV_JOURNALS, {"matching": "loukas", "mix": 0.5}, ""),
    ("Ours", "hybrid", "allocation rule at its regime-chosen mix (mu = 1), Loukas + ER",
     ARXIV_JOURNALS, {"matching": "loukas", "mix": 1.0}, "committed before the runs"),
]

#: Two-sided 5% critical value of Student's t at nine degrees of freedom.
T_CRIT = 2.262

#: Cells read from a 500-epoch journal in which some seeds reached the cap. An
#: epoch-cap ablation estimated the cap at about +0.13 points to a truncated
#: arm. Empty: re-run at 1500/100, the five ER cells that needed it rose by
#: +0.03 to +0.07, so the mark pointed the right way and slightly overstated
#: the effect; they are read from the 1500/100 journals.
DAGGER: dict[str, set[float]] = {}

LADDERS = {
    "main": [0.90, 0.80, 0.70, 0.60, 0.56, 0.52, 0.51],
    "floor": [0.52, 0.5175, 0.515, 0.5125, 0.51, 0.508, 0.506, 0.505],
}


def arm_scores(stems, where, budgets, front="memory"):
    """seed -> accuracy, per budget, first journal that holds the cell wins.

    Journals are listed in preference order, so a 1500-epoch cell shadows a
    500-epoch one at the same budget. Errored rows are dropped, never counted.
    """
    out: dict[float, dict[int, float]] = {}
    source: dict[float, str] = {}
    for stem in stems:
        if not (RESULTS / f"{stem}.jsonl").exists():
            continue                    # an arm not yet run is absent, not fatal
        rows = load([RESULTS / f"{stem}.jsonl"])
        cells: dict[float, dict[int, float]] = defaultdict(dict)
        for r in rows:
            if r.get("error") or r.get(METRIC) is None:
                continue
            if front == "memory" and r.get("budget_on") not in (None, "memory"):
                continue
            if front == "runtime" and r.get("budget_on") != "runtime":
                continue
            if any(r.get(k) != v for k, v in where.items()):
                continue
            b = round(r["budget_ratio"], 4)
            if b in budgets:
                cells[b][r["seed"]] = 100.0 * r[METRIC]
        for b, seeds in cells.items():
            if b not in out:
                out[b], source[b] = seeds, stem
    return out, source


def compute(budgets, arms=None, dagger=None, front="memory"):
    """Every cell of the table, with its marks, as plain data.

    Returns ``(names, cells, gains, ranks, sources)``: ``cells[name][budget]``
    holds mean, sd, n and the bold / second / dagger marks; ``gains[budget]``
    is Ours minus the best other arm, paired, with its t and whether the two
    are statistically tied. The printed tables and the ``--json`` output both
    read this, so the data cannot mark a cell the thesis table does not.
    """
    arms = ARMS if arms is None else arms
    dagger = DAGGER if dagger is None else dagger
    data, sources = {}, {}
    for name, _, _, stems, where, _ in arms:
        data[name], sources[name] = arm_scores(stems, where, budgets, front)
    names = [a[0] for a in arms if data[a[0]]]
    family = {a[0]: a[1] for a in arms}

    cells: dict[str, dict[float, dict]] = defaultdict(dict)
    gains: dict[float, dict] = {}
    ranks: dict[str, list[float]] = defaultdict(list)
    for b in budgets:
        means = {n: statistics.mean(data[n][b].values()) for n in names if b in data[n]}
        order = sorted(means, key=means.get, reverse=True)
        # Rank among the arms that hold this rung; an arm missing a rung is
        # averaged over the rungs it has, never charged a rank it did not earn.
        for i, n in enumerate(order):
            ranks[n].append(i + 1)
        # Bold is "best, or not distinguishable from it": ten paired seeds put
        # the two-sided 5% critical value at |t| = 2.262. Bolding a 0.02-point
        # lead as a win would claim a difference the data cannot see.
        tied = {order[0]} | {n for n in order[1:]
                             if abs(paired_t(data[order[0]][b], data[n][b])[1]) < T_CRIT}
        second = next((n for n in order if n not in tied), None)
        # Identical runs shown under two names (ogbn-arxiv's Ours and pure
        # Loukas) take the same mark.
        seconds = {n for n in order if second is not None and n not in tied
                   and data[n].get(b) == data[second].get(b)}
        for n in means:
            v = list(data[n][b].values())
            cells[n][b] = {"mean": means[n], "sd": statistics.stdev(v), "n": len(v),
                           "bold": n in tied, "second": n in seconds,
                           "dagger": b in dagger.get(n, ())}
        # The best OTHER arm: an arm whose cells are Ours's own runs (on
        # ogbn-arxiv, pure Loukas is the rule at its chosen mu = 1) is Ours,
        # not a rival.
        rival = next((n for n in order if n != "Ours"
                      and data[n].get(b) != data.get("Ours", {}).get(b)), None)
        if rival and "Ours" in means:
            d, t, _ = paired_t(data["Ours"][b], data[rival][b])
            gains[b] = {"diff": d, "t": t, "rival": rival, "tied": abs(t) < T_CRIT}
            # Ours against the best SINGLE method, pure deletion or pure
            # contraction: what mixing adds. The other hybrid rows run the
            # same allocation rule on other operators, so they are left out.
            single = next((n for n in order if family.get(n) in ("deletion", "contraction")
                           and data[n].get(b) != data["Ours"].get(b)), None)
            if single:
                d, t, _ = paired_t(data["Ours"][b], data[single][b])
                gains[b]["single"] = {"diff": d, "t": t, "rival": single,
                                      "tied": abs(t) < T_CRIT}
    return names, cells, gains, ranks, sources


def fmt(cell, latex):
    if latex:
        s = f"{cell['mean']:.2f}\\scriptsize{{$\\pm${cell['sd']:.2f}}}"
        if cell["bold"]:
            s = f"\\textbf{{{s}}}"
        elif cell["second"]:
            s = f"\\underline{{{s}}}"
        return s + ("$^\\dagger$" if cell["dagger"] else "")
    s = f"{cell['mean']:.2f}±{cell['sd']:.2f}"
    if cell["bold"]:
        s = f"**{s}**"
    elif cell["second"]:
        s = f"<u>{s}</u>"
    return s + ("†" if cell["dagger"] else "")


def reference_arxiv() -> dict:
    """The same-session anchor of the ogbn-arxiv block: budget 1.00, ten seeds."""
    rows = [r for r in load([RESULTS / "comparison_arxiv_deletion.jsonl"])
            if not r.get("error") and r.get(METRIC) is not None
            and r.get("budget_ratio") == 1.0]
    v = [100.0 * r[METRIC] for r in rows]
    return {"mean": statistics.mean(v), "sd": statistics.stdev(v), "n": len(v),
            "platform": "RTX 4060", "source": "comparison_arxiv_deletion, budget 1.00"}


BLOCKS = {
    "reddit-memory": dict(
        what="Reddit, peak-memory budget, GCN depth 2, RTX 3090, 1500/100, "
             "ten paired seeds; test accuracy in points",
        front="memory", ladders=None, dagger=None, arms=None),
    "arxiv-runtime": dict(
        what="ogbn-arxiv, runtime budget at equal MEASURED step time (per-arm "
             "budget map), GCN depth 2, RTX 4060, 1500/100, ten paired seeds; "
             "test accuracy in points",
        front="runtime", ladders={"main": [0.95, 0.90, 0.85, 0.80, 0.76]},
        dagger={}, arms=None),
}


def reference() -> dict:
    """The uncompressed anchor: ten seeds on the RTX 3090, the platform every
    arm of the Reddit block ran on. It agrees with the ten-seed RTX 4060
    anchor (95.083 +- 0.034) to 0.009 points."""
    rows = [r for r in load([RESULTS / "uncompressed_reddit_3090.jsonl"])
            if not r.get("error") and r.get(METRIC) is not None]
    v = [100.0 * r[METRIC] for r in rows]
    return {"mean": statistics.mean(v), "sd": statistics.stdev(v), "n": len(v),
            "platform": "RTX 3090", "source": "uncompressed_reddit_3090"}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--block", choices=sorted(BLOCKS), default="reddit-memory")
    p.add_argument("--ladder", choices=sorted(LADDERS), default="main")
    p.add_argument("--budgets", type=float, nargs="+",
                   help="explicit rungs, overriding --ladder")
    p.add_argument("--latex", action="store_true")
    p.add_argument("--json", type=Path,
                   help="write the cells as JSON")
    p.add_argument("--without", nargs="+", default=[], metavar="ARM",
                   help="leave these arms out before marking, for a table "
                        "that does not show them")
    args = p.parse_args()
    block = BLOCKS[args.block]
    arms = ARXIV_ARMS if args.block == "arxiv-runtime" else ARMS
    unknown = set(args.without) - {a[0] for a in arms}
    if unknown:
        p.error(f"--without: no arm named {', '.join(sorted(unknown))}")
    arms = [a for a in arms if a[0] not in args.without]
    ladders = block["ladders"] or LADDERS
    budgets = args.budgets or ladders.get(args.ladder, ladders["main"])
    names, cells, gains, ranks, sources = compute(
        budgets, arms=arms, dagger=block["dagger"], front=block["front"])

    if args.json:
        labels = {a[0]: (a[1], a[2]) for a in arms}
        out = {
            "what": block["what"],
            "bold": f"best, or tied with best (paired t, |t| < {T_CRIT})",
            "dagger": "500-epoch journal with some seeds at the cap; understated",
            "without": args.without,
            "budgets": budgets,
            "reference": reference_arxiv() if args.block == "arxiv-runtime" else reference(),
            "arms": [{"name": n, "family": labels[n][0], "label": labels[n][1],
                      "sources": sorted(set(sources[n].values())),
                      "cells": {str(b): c for b, c in cells[n].items()}}
                     for n in names],
            "gains": {str(b): g for b, g in gains.items()},
        }
        args.json.write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {args.json}", file=sys.stderr)
        return 0

    dash = "--"
    rows = [(b, [fmt(cells[n][b], args.latex) if b in cells[n] else dash for n in names])
            for b in budgets]
    mean_rank = [f"{statistics.mean(ranks[n]):.2f}" if ranks[n] else dash for n in names]
    if args.latex:
        print("\\begin{tabular}{l" + "c" * len(names) + "}\n\\toprule")
        print("budget & " + " & ".join(names) + " \\\\\n\\midrule")
        for b, row in rows:
            print(f"${b}$ & " + " & ".join(row) + " \\\\")
        print("\\midrule\navg.\\ rank & " + " & ".join(mean_rank) + " \\\\")
        print("\\bottomrule\n\\end{tabular}")
    else:
        print("| budget | " + " | ".join(names) + " | Ours − best other |")
        print("|---" * (len(names) + 2) + "|")
        for b, row in rows:
            g = gains.get(b)
            gap = f"{g['diff']:+.2f} ({g['rival']}, t={g['t']:+.1f})" if g else dash
            print(f"| {b} | " + " | ".join(row) + f" | {gap} |")
        print("| avg. rank | " + " | ".join(mean_rank) + " | |")
    print(file=sys.stderr)
    for name, _, label, _, _, note in arms:
        if name in names:
            used = sorted(set(sources[name].values()))
            print(f"{name:10s} {label}; from {', '.join(used)}"
                  + (f" [{note}]" if note else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
