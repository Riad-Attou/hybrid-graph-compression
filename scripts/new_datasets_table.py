"""The thesis tables for the graphs beyond Reddit and ogbn-arxiv.

Three blocks, each read from the ladder journals through
``score_predictions.ladder``, so a table cannot show a cell the scorer did not
score:

    python scripts/new_datasets_table.py --block reddit2 --latex    # every arm, memory budget
    python scripts/new_datasets_table.py --block flickr --latex     # every arm, measured runtime budget
    python scripts/new_datasets_table.py --block tolokers --latex   # every arm, ROC-AUC
    python scripts/new_datasets_table.py --block small --latex      # one row per graph
    python scripts/new_datasets_table.py --block properties --latex # what each graph is

Marks follow ``comparison_table.compute``: bold is the best arm and every arm
tied with it (paired t over ten seeds, |t| < 2.262), underline the best arm
outside that set. *Ours* is the allocation rule on JC + ER at the mix fixed
for that graph before its runs: mu = 1 everywhere except tolokers,
mu = 0. At mu = 1 or 0 it is the same runs as a pure arm, shown twice so the
choice is visible, as on ogbn-arxiv.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_predictions import (AUC_GRAPHS, RESULTS, SMALL_REFERENCES, T_CRIT,  # noqa: E402
                               _measured_floor, ladder)
from summarise_baselines import paired_t  # noqa: E402

#: (label, ladder arm), in the thesis's row order, grouped by family.
ROWS = (("deletion", "random", "Random"), ("", "eff.\\ resistance", "ER"),
        ("contraction", "random matching", "RandMatch"), ("", "Ward-4", "Ward4"),
        ("", "JC", "JC"), ("", "local variation", "Loukas"),
        ("hybrid", "Ward-4 + eff.\\ res.", "Ward4+ER"),
        ("", "local var.\\ + eff.\\ res.", "Loukas+ER"),
        ("", "JC + eff.\\ res.", "JC+ER"))

#: The arm Ours is on each graph: the mix committed before the runs.
OURS = {"reddit2": "JC", "flickr": "JC", "tolokers": "ER",
        **{g: "JC" for g in SMALL_REFERENCES}}

#: Display names and splits, for the properties table.
NAMES = {"reddit2": "Reddit2", "flickr": "Flickr", "cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed",
         "coauthor-cs": "Coauthor-CS", "coauthor-physics": "Coauthor-Physics",
         "amazon-computers": "Amazon-Computers", "amazon-photo": "Amazon-Photo",
         "roman-empire": "roman-empire", "amazon-ratings": "amazon-ratings",
         "questions": "questions", "tolokers": "tolokers"}
SPLIT = {"reddit2": "Reddit's", "flickr": "GraphSAINT's", "cora": "public", "citeseer": "public", "pubmed": "public",
         **{g: "random" for g in ("coauthor-cs", "coauthor-physics",
                                             "amazon-computers", "amazon-photo")},
         **{g: "published" for g in ("roman-empire", "amazon-ratings", "questions",
                                          "tolokers")}}
CLASSES = {"reddit2": 41, "flickr": 7, "cora": 7, "citeseer": 6, "pubmed": 3, "coauthor-cs": 15,
           "coauthor-physics": 5, "amazon-computers": 10, "amazon-photo": 8,
           "roman-empire": 18, "amazon-ratings": 5, "questions": 2, "tolokers": 2}
SMALL = list(SMALL_REFERENCES) + ["tolokers"]


def field(name: str) -> str:
    return "test_roc_auc" if name in AUC_GRAPHS else "test_deployed"


def marks(lad: dict, budget: float, ours: str) -> dict[str, dict]:
    """Each row's mean and mark at one rung, by comparison_table's rule."""
    cells = {arm: lad["cells"][(arm, budget)] for _, _, arm in ROWS}
    cells["Ours"] = cells[ours]
    means = {a: statistics.mean(v.values()) for a, v in cells.items()}
    order = sorted(means, key=means.get, reverse=True)
    tied = {order[0]} | {a for a in order[1:]
                         if abs(paired_t(cells[order[0]], cells[a])[1]) < T_CRIT}
    second = next((a for a in order if a not in tied), None)
    seconds = {a for a in order if second is not None and a not in tied
               and cells[a] == cells[second]}
    return {a: {"mean": means[a], "sd": statistics.stdev(cells[a].values()),
                "bold": a in tied, "second": a in seconds, "rank": order.index(a) + 1}
            for a in cells}


def cell(c: dict, latex: bool) -> str:
    s = f"{c['mean']:.2f}"
    if latex:
        s = f"${s}$"
        return f"$\\mathbf{{{c['mean']:.2f}}}$" if c["bold"] else (
            f"\\underline{{{s}}}" if c["second"] else s)
    return f"**{s}**" if c["bold"] else (f"_{s}_" if c["second"] else s)


def ladder_block(name: str, latex: bool) -> int:
    lad = ladder(RESULTS, name, field(name))
    if lad is None:
        raise SystemExit(f"FATAL: {name}'s ladder is incomplete")
    budgets = lad["budgets"]
    rungs = {b: marks(lad, b, OURS[name]) for b in budgets}
    anchor, edgeless = list(lad["anchor"].values()), list(lad["edgeless"].values())
    sds = [c["sd"] for m in rungs.values() for c in m.values()]
    rows = [(fam, label, arm) for fam, label, arm in ROWS] + [("", "\\emph{Ours}", "Ours")]
    if latex:
        print("\\begin{tabular}{ll" + "c" * len(budgets) + "}\n\\toprule")
        print("& budget & " + " & ".join(f"${b:.4f}$" for b in budgets) + " \\\\")
        print("& $q$ & " + " & ".join(f"${lad['q'][b]:.2f}$" for b in budgets) + " \\\\")
        print("\\midrule")
        for label, xs in (("uncompressed", anchor), ("edgeless", edgeless)):
            print(f"& {label} & \\multicolumn{{{len(budgets)}}}{{c}}"
                  f"{{${statistics.mean(xs):.2f} \\pm {statistics.stdev(xs):.2f}$}} \\\\")
        for fam, label, arm in rows:
            if fam:
                print("\\midrule")
            print(f"{fam} & {label} & " + " & ".join(cell(rungs[b][arm], True) for b in budgets)
                  + " \\\\")
        print("\\bottomrule\n\\end{tabular}")
    else:
        print(f"{name}: anchor {statistics.mean(anchor):.2f} +- {statistics.stdev(anchor):.2f}, "
              f"edgeless {statistics.mean(edgeless):.2f}; budgets "
              + " ".join(f"{b:.4f}" for b in budgets))
        for _, label, arm in rows:
            print(f"  {label.replace(chr(92), ''):24s}" + "".join(
                f"{cell(rungs[b][arm], False):>10s}" for b in budgets))
    ranks = [rungs[b]["Ours"]["rank"] for b in budgets]
    bold = sum(rungs[b]["Ours"]["bold"] for b in budgets)
    print(f"% sd {min(sds):.2f} to {max(sds):.2f}; Ours ({OURS[name]}) bold {bold}/{len(budgets)}, "
          f"mean rank {statistics.mean(ranks):.2f} of {len(rows)}", file=sys.stderr)
    return 0


def small_block(latex: bool) -> int:
    """One row per analytic-budget graph: anchor, published GCN, edgeless, what
    the graph is worth, JC minus ER at the tightest rung, Ours there against
    the anchor, and in how many rungs Ours is bold."""
    if latex:
        print("\\begin{tabular}{lcccccccc}\n\\toprule")
        print("graph & metric & anchor & GCN & edgeless & worth & JC $-$ ER, $q = 0.01$ "
              "& \\emph{Ours} $-$ anchor & bold \\\\\n\\midrule")
    for name in SMALL:
        lad = ladder(RESULTS, name, field(name))
        if lad is None:
            raise SystemExit(f"FATAL: {name}'s ladder is incomplete")
        b = lad["budgets"][-1]
        anchor = statistics.mean(lad["anchor"].values())
        edgeless = statistics.mean(lad["edgeless"].values())
        jc_er, t, _ = paired_t(lad["cells"][("JC", b)], lad["cells"][("ER", b)])
        ours = statistics.mean(lad["cells"][(OURS[name], b)].values()) - anchor
        bold = sum(marks(lad, x, OURS[name])["Ours"]["bold"] for x in lad["budgets"])
        published = {"tolokers": 83.64}.get(name) or SMALL_REFERENCES[name][0]
        metric = "AUC" if name in AUC_GRAPHS else "acc."
        if latex:
            print(f"{NAMES[name]} & {metric} & ${anchor:.2f}$ & ${published:.2f}$ & "
                  f"${edgeless:.2f}$ & ${anchor - edgeless:+.2f}$ & ${jc_er:+.2f}$ & "
                  f"${ours:+.2f}$ & ${bold}/{len(lad['budgets'])}$ \\\\")
        else:
            print(f"{name:17s} {metric:4s} anchor {anchor:6.2f} (GCN {published:6.2f}) edgeless "
                  f"{edgeless:6.2f} worth {anchor - edgeless:+7.2f}  JC-ER {jc_er:+7.2f} "
                  f"(t {t:+.1f})  Ours({OURS[name]})-anchor {ours:+6.2f}  bold {bold}/7")
    if latex:
        print("\\bottomrule\n\\end{tabular}")
    return 0


def properties_block(latex: bool) -> int:
    """What each new graph is, from its anchor's own journal row: nodes, edges,
    feature width as trained, classes, split, metric, budgeted resource and the
    measured deletion floor on that resource."""
    if latex:
        print("\\begin{tabular}{lrrrrlll}\n\\toprule")
        print("graph & nodes & edges & features & classes & split & resource & floor \\\\\n\\midrule")
    for name in ["reddit2", "flickr"] + SMALL:
        row = json.loads((RESULTS / f"{name}_del_res.jsonl").read_text().splitlines()[0])
        resource = {"memory": "memory", "runtime": "runtime"}.get(row["budget_on"], "FLOPs")
        # A mapped ladder's rows carry the fitted price's floor; its rungs sit
        # above the map's measured one (Flickr: 0.8578, not 0.8978).
        floor = (row.get("budget_map") and _measured_floor(row["budget_map"])) or row["floor"]
        vals = (f"{row['n_original']:,}", f"{row['m_original']:,}", f"{row['dim']:,}",
                str(CLASSES[name]), SPLIT[name], resource, f"{floor:.4f}")
        if latex:
            print(f"{NAMES[name]} & " + " & ".join(
                f"${v.replace(',', chr(92) + ',')}$" if v[0].isdigit() else v for v in vals) + " \\\\")
        else:
            print(f"{name:17s} " + "  ".join(vals))
    if latex:
        print("\\bottomrule\n\\end{tabular}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--block", choices=("reddit2", "flickr", "tolokers", "small", "properties"),
                   default="reddit2")
    p.add_argument("--latex", action="store_true")
    args = p.parse_args()
    if args.block == "small":
        return small_block(args.latex)
    if args.block == "properties":
        return properties_block(args.latex)
    return ladder_block(args.block, args.latex)


if __name__ == "__main__":
    raise SystemExit(main())
