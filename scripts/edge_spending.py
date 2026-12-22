"""How each coarsener spends its budget, and whether the fidelity branch ranks them.

At equal measured cost a coarsener can remove many nodes and few edges or the
reverse. This tabulates, for Ward at cap 4, the level-structured random
matching, algebraic distance (JC) and local variation at every budget point of
the three sparse graphs with a measured budget, nodes kept, edges kept and edges
removed per node removed, then scores the four with ogbn-arxiv's fitted
fidelity branch

    F = A_ref - b_V r_V + b_E log(p_E),    r_V = 1 - |V'|/|V|,  p_E = |E'|/|E|

(``two_branch_fit.py``, log branch) and counts the pairs of coarseners at each
budget point that the branch orders as training did.

    python scripts/edge_spending.py            # markdown, every budget point
    python scripts/edge_spending.py --latex    # the thesis table's rows

Reddit is printed beside them for reference: it is ceiling-limited, so the
branch is not expected to rank there. Reads the trained journals; the counts
are the compressed graph's, identical on every seed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

#: ogbn-arxiv's fidelity branch, log form (two_branch_fit.py): accuracy lost
#: per unit of node-removal fraction, and gained per unit of log edge retention.
B_V, B_E = 0.0171, 0.0466

COARSENERS = {"Ward-4": {"matching": "ward", "size_cap": 4},
              "random matching": {"matching": "random_matching"},
              "JC": {"matching": "algebraic_jc"},
              "LV": {"matching": "loukas"}}
DISPLAY = {"Ward-4": "Ward-4", "random matching": "random matching",
           "JC": "algebraic distance", "LV": "local variation"}

SOURCES = {
    "arxiv": ["comparison_arxiv_ward", "comparison_arxiv_external"],
    "reddit2": ["reddit2_ward4", "reddit2_randmatch", "reddit2_external"],
    "flickr": ["flickr_ward4", "flickr_randmatch", "flickr_external"],
    "reddit": ["cap4_reddit_memory_3090", "crossing_cap4_3090", "random_matching_cap4_3090",
               "baselines_jc_3090", "crossing_jc_3090", "baselines_loukas_3090",
               "crossing_loukas_3090"],
}
NAMES = {"arxiv": "ogbn-arxiv", "reddit2": "Reddit2", "flickr": "Flickr", "reddit": "Reddit"}


def fidelity(n: int, m: int, n0: int, m0: int) -> float:
    """The branch's change from the uncompressed graph, in points."""
    return 100 * (-B_V * (1 - n / n0) + B_E * math.log(m / m0))


def concordance(pred: dict[str, float], acc: dict[str, float]) -> tuple[int, int]:
    """Pairs the branch orders as training did, and pairs it orders at all."""
    agree = total = 0
    for a, b in itertools.combinations(pred, 2):
        s = (pred[a] - pred[b]) * (acc[a] - acc[b])
        if s != 0:
            total += 1
            agree += s > 0
    return agree, total


def compressed(name: str, budgets: list[float]) -> dict[tuple[str, float], dict]:
    """The first pure-contraction row per coarsener and budget point."""
    root = Path(__file__).resolve().parents[1] / "results"
    places = 6 if name in ("reddit2", "flickr") else 4
    wanted = {round(b, places) for b in budgets}
    out: dict[tuple[str, float], dict] = {}
    for stem in SOURCES[name]:
        for line in (root / f"{stem}.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("error") or r.get("mix") != 1.0:
                continue
            b = round(r["budget_ratio"], places)
            for arm, where in COARSENERS.items():
                if b in wanted and all(r.get(k) == v for k, v in where.items()):
                    out.setdefault((arm, b), r)
    return out


def analyse(name: str, means: dict[str, dict[float, float]]) -> dict:
    budgets = sorted(means["JC"], reverse=True)
    rows = compressed(name, budgets)
    points, agree, total = [], 0, 0
    for b in budgets:
        key = round(b, 6 if name in ("reddit2", "flickr") else 4)
        cells = {}
        for arm in COARSENERS:
            r = rows[(arm, key)]
            n, m, n0, m0 = r["n_nodes"], r["n_edges"], r["n_original"], r["m_original"]
            cells[arm] = {"nodes": n, "edges": m, "per_node": (m0 - m) / (n0 - n),
                          "branch": fidelity(n, m, n0, m0), "accuracy": means[arm][b]}
        a, t = concordance({k: c["branch"] for k, c in cells.items()},
                           {k: c["accuracy"] for k, c in cells.items()})
        agree, total = agree + a, total + t
        points.append({"budget": b, "cells": cells, "agree": a, "pairs": t})
    return {"points": points, "agree": agree, "pairs": total}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--latex", action="store_true")
    args = p.parse_args()
    import policy_shortfall as ps

    graphs = ps.load_graphs()
    results = {g: analyse(g, graphs[g]["means"]) for g in SOURCES}
    if args.latex:
        for g in ("arxiv", "reddit2", "flickr"):
            pts = results[g]["points"]
            first, last = pts[0]["cells"], pts[-1]["cells"]
            for i, arm in enumerate(COARSENERS):
                lead = NAMES[g] if i == 0 else ""
                print(f"        {lead} & {DISPLAY[arm]} & "
                      f"${first[arm]['per_node']:.1f}$ & ${last[arm]['per_node']:.1f}$ & "
                      f"${last[arm]['branch']:+.2f}$ & ${last[arm]['accuracy']:.2f}$ \\\\")
            print(f"        % concordant pairs: {results[g]['agree']} of {results[g]['pairs']}")
            print(r"        \midrule")
        return 0
    for g, res in results.items():
        print(f"## {NAMES[g]}: the branch orders {res['agree']} of {res['pairs']} pairs as "
              f"training did")
        print("| budget | coarsener | nodes kept | edges kept | edges removed per node removed "
              "| branch | trained |")
        print("|---|---|---|---|---|---|---|")
        for pt in res["points"]:
            for arm, c in pt["cells"].items():
                print(f"| {pt['budget']:g} | {arm} | {c['nodes']} | {c['edges']} | "
                      f"{c['per_node']:.1f} | {c['branch']:+.2f} | {c['accuracy']:.2f} |")
        print()
        print("| budget | Ward-4 minus random matching, branch | trained |")
        print("|---|---|---|")
        for pt in res["points"]:
            w, r = pt["cells"]["Ward-4"], pt["cells"]["random matching"]
            print(f"| {pt['budget']:g} | {w['branch'] - r['branch']:+.2f} | "
                  f"{w['accuracy'] - r['accuracy']:+.2f} |")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
