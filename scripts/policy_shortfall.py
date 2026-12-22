"""The proposed method against every fixed choice of family and mix.

One table across the four graphs with a measured budget -- Reddit and Reddit2
at equal peak memory, ogbn-arxiv and Flickr at equal measured step time, 26
budget points -- and one table of the share's regret:

    python scripts/policy_shortfall.py              # markdown, both tables
    python scripts/policy_shortfall.py --latex      # booktabs rows, for the thesis

A *fixed method* is one operator at one share, the same on every graph: pure ER
deletion, pure JC, the even JC + ER mixture, and so on. *Ours* changes share by
graph, at the share its selector fixed before each ladder (thesis
``tab:selector``). Its plug-ins are reported two ways, never one silently: as
committed (local variation + ER on Reddit and ogbn-arxiv, fixed before their runs;
JC + ER on every later graph) and on JC + ER throughout, a pair chosen after
the Reddit and ogbn-arxiv results.

At each budget point the *best* is the highest mean among every arm trained
there, extra columns included (redundancy, DSpar, heavy-edge, the shipped-cap
Ward). A method's *shortfall* is the best mean minus its own; *bold* is the
per-graph table's mark (best, or tied with it by paired t over ten seeds), so a
shortfall under the noise floor still counts as tied.

The *regret of the share* holds the plug-ins fixed and asks only whether the
share was right: for the pair (C, D) the three candidates are pure D, the even
mixture, and pure C, and regret is the best of the three minus the chosen one.

Reads the journals through the two table scripts, so this table cannot show a
cell the per-graph tables do not.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

#: The canonical name of each arm that is trained on all four graphs, from each
#: table script's own short names. Reddit's "Ours" is the Loukas + ER mixture
#: at mu = 0.5, which is the fixed even Loukas mixture on that graph; the
#: ogbn-arxiv and new-graph "Ours" rows are copies of a pure arm and are
#: dropped so no run is counted twice.
CANON = {"Random": "random deletion", "ER": "ER", "RandMatch": "random matching",
         "Ward-4": "Ward-4", "Ward4": "Ward-4", "JC": "JC", "Loukas": "LV",
         "Ward-4+ER": "Ward-4 + ER", "Ward4+ER": "Ward-4 + ER", "JC+ER": "JC + ER",
         "Loukas+ER": "LV + ER"}

GRAPHS = ("reddit", "arxiv", "reddit2", "flickr")
DISPLAY = {"reddit": "Reddit", "arxiv": "ogbn-arxiv", "reddit2": "Reddit2",
           "flickr": "Flickr"}

#: The fixed methods, in the table's order: hybrids, contraction, deletion.
FIXED = ("JC + ER", "LV + ER", "Ward-4 + ER", "JC", "LV", "Ward-4",
         "random matching", "ER", "random deletion")

#: The arm Ours is at each graph. The share is the selector's (thesis
#: tab:selector); the pair is as committed, or JC + ER throughout.
OURS = {
    "Ours, as committed": {"reddit": "LV + ER", "arxiv": "LV", "reddit2": "JC",
                           "flickr": "JC"},
    "Ours, JC + ER throughout": {"reddit": "JC + ER", "arxiv": "JC", "reddit2": "JC",
                                 "flickr": "JC"},
}

#: The committed share and pair per graph, for the regret table.
COMMITTED = {"reddit": ("LV", 0.5), "arxiv": ("LV", 1.0), "reddit2": ("JC", 1.0),
             "flickr": ("JC", 1.0)}


def candidates(pair: str) -> dict[float, str]:
    """The three shares the rule was trained at, for one contraction plug-in."""
    return {0.0: "ER", 0.5: f"{pair} + ER", 1.0: pair}


def shortfalls(means: dict[str, dict[float, float]]) -> dict[str, dict[float, float]]:
    """Best mean at each budget point minus each arm's mean there."""
    budgets = sorted({b for cells in means.values() for b in cells}, reverse=True)
    best = {b: max(cells[b] for cells in means.values() if b in cells) for b in budgets}
    return {arm: {b: best[b] - m for b, m in cells.items()} for arm, cells in means.items()}


def summarise(graphs: dict[str, dict], arm_at: dict[str, str]) -> dict:
    """A method's per-graph worst shortfall, its overall worst and mean, and the
    number of budget points where it is bold. ``graphs[g]`` holds ``means`` and
    ``bold`` keyed by arm then budget; ``arm_at[g]`` is the method's arm there."""
    per, every, bold = {}, [], 0
    for g, data in graphs.items():
        gaps = shortfalls(data["means"])[arm_at[g]]
        per[g] = max(gaps.values())
        every += list(gaps.values())
        bold += sum(data["bold"][arm_at[g]].values())
    return {"per_graph": per, "worst": max(every), "mean": sum(every) / len(every),
            "bold": bold, "points": len(every)}


def share_regret(means: dict[str, dict[float, float]], pair: str) -> dict[float, dict[float, float]]:
    """Regret of each share at each budget point, the plug-ins held fixed."""
    arms = candidates(pair)
    out: dict[float, dict[float, float]] = {mu: {} for mu in arms}
    for b in means[arms[0.0]]:
        acc = {mu: means[arm][b] for mu, arm in arms.items()}
        top = max(acc.values())
        for mu, a in acc.items():
            out[mu][b] = top - a
    return out


def _canonical(cells: dict[str, dict[float, dict]], drop: set[str]) -> dict:
    """``means`` and ``bold`` keyed by canonical arm, extra columns kept under
    their own names so they still count towards the best."""
    means, bold = {}, {}
    for name, by_b in cells.items():
        if name in drop:
            continue
        key = CANON.get(name, name)
        means[key] = {b: c["mean"] for b, c in by_b.items()}
        bold[key] = {b: bool(c["bold"]) for b, c in by_b.items()}
    return {"means": means, "bold": bold}


def load_graphs() -> dict[str, dict]:
    """Every arm's cell means and marks on the four graphs, from the journals."""
    import comparison_table as ct
    import new_datasets_table as nt
    from score_predictions import RESULTS, ladder

    out = {}
    for g, block, arms in (("reddit", "reddit-memory", ct.ARMS),
                           ("arxiv", "arxiv-runtime", ct.ARXIV_ARMS)):
        spec = ct.BLOCKS[block]
        budgets = (spec["ladders"] or ct.LADDERS)["main"]
        _, cells, _, _, _ = ct.compute(budgets, arms=arms, dagger=spec["dagger"],
                                       front=spec["front"])
        data = _canonical(cells, drop={"Ours"} if g == "arxiv" else set())
        if g == "reddit":                      # Reddit's Ours is the fixed LV mixture
            data["means"]["LV + ER"] = data["means"].pop("Ours")
            data["bold"]["LV + ER"] = data["bold"].pop("Ours")
        out[g] = data
    for g in ("reddit2", "flickr"):
        lad = ladder(RESULTS, g, nt.field(g))
        if lad is None:
            raise SystemExit(f"FATAL: {g}'s ladder is incomplete")
        rungs = {b: nt.marks(lad, b, nt.OURS[g]) for b in lad["budgets"]}
        cells = {arm: {b: rungs[b][arm] for b in lad["budgets"]}
                 for arm in rungs[lad["budgets"][0]]}
        out[g] = _canonical(cells, drop={"Ours"})
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--latex", action="store_true")
    args = p.parse_args()
    graphs = load_graphs()

    rows = {name: summarise(graphs, arm_at) for name, arm_at in OURS.items()}
    rows.update({arm: summarise(graphs, {g: arm for g in GRAPHS}) for arm in FIXED})
    points = next(iter(rows.values()))["points"]
    if args.latex:
        for name, r in rows.items():
            cells = " & ".join(f"${r['per_graph'][g]:.2f}$" for g in GRAPHS)
            print(f"{name} & {cells} & ${r['worst']:.2f}$ & ${r['mean']:.2f}$ & "
                  f"${r['bold']}$ \\\\")
    else:
        print("| method | " + " | ".join(DISPLAY[g] for g in GRAPHS)
              + f" | worst | mean | best or tied (of {points}) |")
        print("|---" * (len(GRAPHS) + 4) + "|")
        for name, r in rows.items():
            print(f"| {name} | " + " | ".join(f"{r['per_graph'][g]:.2f}" for g in GRAPHS)
                  + f" | {r['worst']:.2f} | {r['mean']:.3f} | {r['bold']} |")

    print()
    worst = {"committed": 0.0, 0.0: 0.0, 0.5: 0.0, 1.0: 0.0}
    print("| graph | plug-ins | committed share | committed | mu = 0 | mu = 0.5 | mu = 1 |")
    print("|---|---|---|---|---|---|---|")
    for g in GRAPHS:
        pair, mu = COMMITTED[g]
        reg = share_regret(graphs[g]["means"], pair)
        w = {m: max(r.values()) for m, r in reg.items()}
        worst = {k: max(worst[k], w[mu] if k == "committed" else w[k]) for k in worst}
        print(f"| {DISPLAY[g]} | {pair} + ER | {mu:g} | {w[mu]:.2f} | {w[0.0]:.2f} | "
              f"{w[0.5]:.2f} | {w[1.0]:.2f} |")
    print(f"| worst | | | {worst['committed']:.2f} | {worst[0.0]:.2f} | {worst[0.5]:.2f} | "
          f"{worst[1.0]:.2f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
