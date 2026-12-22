"""The selector of thesis Algorithm 3, applied mechanically to the dry runs.

Fixes the share mu in {0, 1/2, 1} for one graph from what exists before its
ladder trains: the ten-seed uncompressed and edgeless VALIDATION accuracies,
the coarsener's ceiling slack s on the validation split (measured on Reddit's
memory budget, ``validation_slack``), and, at every budget point, pure
contraction's training-split ceiling and pure deletion's connectivity. No input
reads a test label; the test split serves only the final evaluation.

    python scripts/selector.py

1. The ceiling can bind at budget b if ``C_tr(b) - s < A_ref``. If it can bind
   nowhere, mu = 1.
2. Otherwise deletion holds if its dry-run graph at the lowest budget point is
   connected (largest component at least ``LCC_MIN`` of the nodes and at most
   ``ISOLATED_MAX`` of them isolated), or if its loss from fragmentation is
   smaller than contraction's loss to the ceiling. Deletion at its floor is the
   edgeless graph, so its loss is bounded by ``A_ref - A_edgeless``;
   contraction's is ``A_ref - min_b (C_tr(b) - s)``. If deletion holds, mu = 0.
3. Otherwise mu = 1/2.

The ceiling is an accuracy, so ``A_ref`` and ``A_edgeless`` are validation
accuracies on every graph, the ROC-AUC graphs included, and ``s`` is the mean
of ``ceiling_train - valid_deployed`` over the near-floor rungs ``NEAR_FLOOR``
of the coarsener's Reddit pure-contraction ladder: 3.45 (Loukas), 3.50
(algebraic JC), 4.79 (Ward cap 4). The connectivity thresholds were fixed
before this was encoded; nothing here was tuned to reproduce a committed share.

Every share is the same under test-split calibration, on all 15 graphs.
``--margins`` prints how far each graph's bound sits from flipping the
decision.

Reddit and ogbn-arxiv have no separate dry-run journal: their inputs are read
from the trained rows, whose compression fields a dry run records identically
(the compressed graph is the same on every seed, and it reads training labels
only).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import operator_slack  # noqa: E402
from score_predictions import RESULTS  # noqa: E402

#: Deletion "stays connected" at the lowest budget point: largest component
#: share and isolated-node share of the original graph.
LCC_MIN = 0.99
ISOLATED_MAX = 0.005

#: Reddit memory-budget rungs over which the ceiling slack is flat (the
#: near-floor ladder); the slack is their mean.
NEAR_FLOOR = (0.52, 0.5175, 0.515, 0.5125, 0.51, 0.508, 0.506, 0.505)

SMALL = ("cora", "citeseer", "pubmed", "coauthor-cs", "coauthor-physics",
         "amazon-computers", "amazon-photo", "amazon-ratings", "roman-empire",
         "questions")

#: Per graph: the coarsener Ours runs on, the journals holding its pure
#: contraction and pure ER deletion at every budget point, the anchor and
#: edgeless journals, the budget points, and the share committed before the
#: ladder (Reddit's in sample).
GRAPHS: dict[str, dict] = {
    "reddit": dict(
        matching="loukas", committed=0.5,
        contraction=["baselines_loukas_3090", "crossing_loukas_3090"],
        deletion=["deletion_res_3090", "crossing_reddit_long_3090",
                  "crossing_reddit_memory_3090", "ladder_reddit_memory_res_3090"],
        anchor="uncompressed_reddit_3090", edgeless="edgeless_reddit",
        budgets=(0.90, 0.80, 0.70, 0.60, 0.56, 0.52, 0.51)),
    "arxiv": dict(
        matching="loukas", committed=1.0,
        contraction=["comparison_arxiv_external"],
        deletion=["comparison_arxiv_deletion"],
        anchor="uncompressed_arxiv_10seed", edgeless="edgeless_arxiv",
        budgets=(0.95, 0.90, 0.85, 0.80, 0.76)),
}
for _g, _mu in [("reddit2", 1.0), ("flickr", 1.0), ("tolokers", 0.0)] + [(g, 1.0) for g in SMALL]:
    GRAPHS[_g] = dict(matching="algebraic_jc", committed=_mu,
                      contraction=[f"dry_{_g}_external.dryrun"],
                      deletion=[f"dry_{_g}_del_res.dryrun"],
                      anchor=f"{_g}_anchor", edgeless=f"{_g}_edgeless", budgets=None)


def select(anchor: float, edgeless: float, slack: float,
           ceilings: dict[float, float],
           deletion: dict[float, tuple[float, float]]) -> dict:
    """Algorithm 3 on one graph. ``ceilings`` maps budget to pure contraction's
    ``ceiling_train`` in points; ``deletion`` maps budget to pure deletion's
    (largest-component share, isolated share). Returns the share and why."""
    bound = {b: c - slack for b, c in ceilings.items()}
    binds_at = sorted((b for b, v in bound.items() if v < anchor), reverse=True)
    out = {"binds_at": binds_at, "ceiling_loss": max(0.0, anchor - min(bound.values())),
           "fragmentation_loss": anchor - edgeless, "connected": None}
    if not binds_at:
        return {**out, "mu": 1.0, "step": 1}
    lcc, isolated = deletion[min(deletion)]
    out["connected"] = lcc >= LCC_MIN and isolated <= ISOLATED_MAX
    if out["connected"] or out["fragmentation_loss"] < out["ceiling_loss"]:
        return {**out, "mu": 0.0, "step": 2}
    return {**out, "mu": 0.5, "step": 3}


def _rows(stem: str) -> list[dict]:
    path = RESULTS / f"{stem}.jsonl"
    out = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not row.get("error"):
            out.append(row)
    return out


def _accuracy(stem: str) -> float:
    """Mean validation accuracy over a reference journal's seeds, in points."""
    return statistics.mean(100 * r["valid_deployed"] for r in _rows(stem)
                           if r.get("valid_deployed") is not None)


def validation_slack(matching: str) -> float:
    """Mean ``ceiling_train - valid_deployed`` of the coarsener's Reddit pure
    contraction over ``NEAR_FLOOR``, in points."""
    for _label, stems, where in operator_slack.ARMS:
        if where["matching"] == matching:
            data = operator_slack.cells(stems, where)
            gaps = [100 * statistics.mean(r["ceiling_train"] - r["valid_deployed"]
                                          for r in data[b])
                    for b in NEAR_FLOOR if b in data]
            if len(gaps) != len(NEAR_FLOOR):
                raise SystemExit(f"FATAL: {matching} lacks near-floor Reddit rows")
            return statistics.mean(gaps)
    raise SystemExit(f"FATAL: no Reddit slack ladder for {matching}")


def _first(stems: list[str], where: dict, budgets) -> dict[float, dict]:
    """The first row per budget point matching ``where``, journals in order."""
    out: dict[float, dict] = {}
    for stem in stems:
        for r in _rows(stem):
            b = round(r["budget_ratio"], 6)
            if (budgets is None or b in budgets) and b not in out \
                    and all(r.get(k) == v for k, v in where.items()):
                out[b] = r
    return out


def inputs(name: str) -> dict:
    """Everything the selector reads for one graph, from the journals."""
    spec = GRAPHS[name]
    contraction = _first(spec["contraction"], {"matching": spec["matching"], "mix": 1.0},
                         spec["budgets"])
    deletion = _first(spec["deletion"], {"deletion": "resistance", "mix": 0.0},
                      spec["budgets"])
    if spec["budgets"] is not None:
        missing = set(spec["budgets"]) - (set(contraction) & set(deletion))
        if missing:
            raise SystemExit(f"FATAL: {name} has no dry-run row at {sorted(missing)}")
    return {"anchor": _accuracy(spec["anchor"]), "edgeless": _accuracy(spec["edgeless"]),
            "slack": validation_slack(spec["matching"]),
            "ceilings": {b: 100 * r["ceiling_train"] for b, r in contraction.items()},
            "deletion": {b: (r["largest_fraction"], r["isolated"] / r["n_original"])
                         for b, r in deletion.items()}}


def margin(x: dict) -> float:
    """Points between the lowest ceiling bound and ``A_ref``: positive means
    the ceiling clears the reference everywhere, so ``A_ref`` or ``s`` would
    have to move this far to change step 1."""
    return min(c - x["slack"] for c in x["ceilings"].values()) - x["anchor"]


def main() -> int:
    show_margins = "--margins" in sys.argv[1:]
    print("| graph | coarsener | s | A_ref | ceiling binds at | deletion connected | "
          "fragmentation / ceiling loss | selector | committed |"
          + (" margin |" if show_margins else ""))
    print("|---|---|---|---|---|---|---|---|---|" + ("---|" if show_margins else ""))
    differ = []
    for name, spec in GRAPHS.items():
        x = inputs(name)
        s = select(**x)
        binds = (", ".join(f"{b:g}" for b in s["binds_at"]) if s["binds_at"] else "nowhere")
        conn = "n/a" if s["connected"] is None else ("yes" if s["connected"] else "no")
        losses = ("n/a" if s["step"] == 1
                  else f"{s['fragmentation_loss']:.2f} / {s['ceiling_loss']:.2f}")
        mark = "" if s["mu"] == spec["committed"] else " **differs**"
        print(f"| {name} | {spec['matching']} | {x['slack']:.2f} | {x['anchor']:.2f} | "
              f"{binds} | {conn} | {losses} | {s['mu']:g}{mark} | {spec['committed']:g} |"
              + (f" {margin(x):+.2f} |" if show_margins else ""))
        if mark:
            differ.append(name)
    print()
    print(f"reproduces {len(GRAPHS) - len(differ)} of {len(GRAPHS)} committed shares"
          + (f"; differs on {', '.join(differ)}" if differ else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
