"""Score the predictions committed for Reddit2, tolokers, the ten small graphs
and Flickr before their runs.

Read-only by design: it applies each prediction's stated rule to the journals
and prints the verdict, and it never writes, so a prediction can be scored but
not revised. It covers the bootstrap checks and the dry-run ceilings, the
ladder rules for tolokers and the ten small graphs, paired over the ten seeds
with |t| >= 2.262 as "significant", the comparison table's convention,
Reddit2's ladder rules (``reddit2-absolute-edges``, which needs only the ER
arm, and three that need the whole ladder), and Flickr's (measured runtime
budget, read against each session's own anchor).

Each prediction has a descriptive key, ``<graph>-<claim>``, which is what the
report prints; the result dictionaries use the claim in snake case.

    .venv/bin/python scripts/score_predictions.py
"""

from __future__ import annotations

import functools
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarise_baselines import paired_t  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

#: Two-sided 5% critical value at nine degrees of freedom, as in comparison_table.
T_CRIT = 2.262

#: Each coarsener's near-floor slack on Reddit, in points (operator_slack.py),
#: which the Reddit2 predictions carry over. The random matching has none recorded.
SLACK = {"algebraic_jc": 3.50, "loukas": 3.49, "ward": 4.80}

#: Welch's |t| threshold the Reddit2 reference checks were committed with.
WELCH_T = 2.26

#: Reddit2's nodes and undirected edges, at which Reddit's memory fit prices it.
REDDIT2_SIZE = (232965, 11606919)

#: The rung at and below which a ladder rule counts as near the minimum
#: reachable budget.
NEAR_FLOOR_Q = 0.03

#: reddit2-fidelity-limited: how far below ``ceiling_train - s`` each pure
#: contraction cell must sit, in points.
FIDELITY_MARGIN = 0.5

#: reddit2-jc-beats-er: pure JC's lead over pure ER, in points, at q = 0.1 and
#: at q <= NEAR_FLOOR_Q.
REDDIT2_JC_LEAD = {0.1: 1.0, NEAR_FLOOR_Q: 10.0}

#: Flickr's committed ranges and tolerances, in points (runtime in budget points).
FLICKR_RULES = {"anchor_range": (46.2, 52.2), "worth_range": (2.0, 8.0),
                "reach_edgeless": 1.0, "ward_from_q": 0.2,
                "runtime_worst": 2.0, "runtime_spread": 3.0}

#: The ten small graphs' committed thresholds: anchor within this of the
#: published GCN (points); the worth asked where no graph-free model is
#: published (Planetoid, points); the lowest pure-contraction ceiling; and the
#: worth from which the near-floor JC margin is asked (points).
SMALL_RULES = {"anchor_within": 4.0, "planetoid_worth": 5.0, "min_ceiling": 0.95,
               "margin_min_worth": 3.0}

#: tolokers-ceilings-match-control: JC's and Loukas's ceilings within this many
#: points of the capped control's, and every ceiling at the tightest rung below
#: the second value.
TOLOKERS_CEILING_RULES = {"within": 2.0, "tightest_below": 0.90}


def values(path: Path, field: str, scale: float = 1.0) -> list[float]:
    """One field from every successful row of a journal."""
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not row.get("error") and row.get(field) is not None:
            out.append(scale * row[field])
    return out


def welch(a: list[float], b: list[float]) -> tuple[float, float]:
    """Difference of means and Welch's t, unpaired."""
    diff = statistics.mean(a) - statistics.mean(b)
    se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    return diff, (diff / se if se > 0 else 0.0)


def bracket(xs: list[float], lo: float, hi: float) -> dict:
    mean = statistics.mean(xs)
    return {"mean": mean, "n": len(xs), "pass": lo <= mean <= hi}


def _dry(results: Path, stem: str) -> list[dict]:
    path = Path(results) / f"{stem}.dryrun.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _pure_contraction(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("mix") == 1.0 and r.get("ceiling_train") is not None]


def score_tolokers_ceilings(results: Path) -> dict:
    """tolokers-ceilings-match-control: JC's and Loukas's ceiling within 2
    points of the capped control's at every rung, and every pure-contraction
    ceiling below 0.90 at the tightest rung. The revisit fires if JC buys more
    than 2 points."""
    rows = []
    for stem in ("dry_tolokers_external", "dry_tolokers_ward4", "dry_tolokers_randmatch"):
        rows += _pure_contraction(_dry(results, stem))
    control = {r["budget_ratio"]: r["ceiling_train"] for r in rows
               if r["matching"] == "random_matching" and r.get("size_cap") == 4}
    gaps = [(r["matching"], r["budget_ratio"], 100 * (r["ceiling_train"] - control[r["budget_ratio"]]))
            for r in rows if r["matching"] in ("algebraic_jc", "loukas")
            and r["budget_ratio"] in control]
    tightest = min((r["budget_ratio"] for r in rows), default=None)
    at_tightest = [r["ceiling_train"] for r in rows if r["budget_ratio"] == tightest]
    rule = TOLOKERS_CEILING_RULES
    within = bool(gaps) and all(abs(g) <= rule["within"] for _, _, g in gaps)
    below = bool(at_tightest) and all(c < rule["tightest_below"] for c in at_tightest)
    return {"gaps": gaps, "tightest": tightest, "at_tightest": at_tightest,
            "within_2_points": within, "tightest_below_0.90": below,
            "pass": within and below,
            "revisit_mix": any(m == "algebraic_jc" and g > rule["within"] for m, _, g in gaps)}


def reddit2_ceilings(results: Path) -> tuple[list[dict], bool]:
    """Reddit2: every contraction cell's ceiling_train and ceiling_train - s,
    and the revisit of reddit2-contraction-corner, which fires if a pure-JC
    ceiling is below 0.98."""
    table = []
    for stem in ("dry_reddit2_external", "dry_reddit2_ward4", "dry_reddit2_randmatch"):
        for r in _pure_contraction(_dry(results, stem)):
            ceiling = 100 * r["ceiling_train"]
            slack = SLACK.get(r["matching"])
            table.append({"matching": r["matching"], "budget": r["budget_ratio"],
                          "ceiling": ceiling,
                          "bound": None if slack is None else ceiling - slack})
    revisit = any(r["matching"] == "algebraic_jc" and r["ceiling"] < 98.0 for r in table)
    return table, revisit


#: reddit2-absolute-edges' committed table: pure ER deletion's loss against
#: Reddit2's own anchor at each rung `q`, in points, under the absolute reading
#: (linear in edges) and the relative alternative. Display only; the rule is
#: `_absolute_edges_rule`.
ABSOLUTE_EDGES_PREDICTED = {0.8: (-0.06, 0.00), 0.6: (-0.14, -0.03), 0.4: (-0.55, -0.00),
                            0.2: (-1.05, -0.09), 0.1: (-2.55, -0.40), 0.03: (-18.2, -1.37),
                            0.01: (-32.7, -9.3)}


def _absolute_edges_rule(q: float, loss: float) -> bool | None:
    """reddit2-absolute-edges as scored: within 1 point of the anchor at
    q >= 0.4, between 1 and 5 points below at q = 0.1, more than 10 below at
    q = 0.03; no rule elsewhere."""
    if q >= 0.4:
        return abs(loss) <= 1.0
    if q == 0.1:
        return -5.0 <= loss <= -1.0
    if q == 0.03:
        return loss < -10.0
    return None


def score_reddit2_absolute_edges(results: Path) -> dict | None:
    """reddit2-absolute-edges: where pure ER deletion collapses on Reddit2,
    against its own anchor, as a difference of means. Needs only the ER arm, so
    it is scored before the rest of the ladder; ``None`` until every rung of
    that arm holds every seed the anchor ran."""
    results = Path(results)
    arm, anchor_path = results / "reddit2_del_res.jsonl", results / "reddit2_anchor.jsonl"
    if not (arm.exists() and anchor_path.exists()):
        return None
    anchor = _by_seed(anchor_path, "test_deployed")
    cells: dict[float, dict[int, float]] = defaultdict(dict)
    q = {}
    for line in arm.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("error") or row.get("test_deployed") is None or row.get("mix") != 0.0:
            continue
        b = round(row["budget_ratio"], 6)
        cells[b][row["seed"]] = 100 * row["test_deployed"]
        exact = (row["budget_ratio"] - row["floor"]) / (1 - row["floor"])
        q[b] = _rung(exact)
    if len(q) < len(ABSOLUTE_EDGES_PREDICTED) or any(not set(anchor) <= set(cells[b]) for b in q):
        return None
    base = statistics.mean(anchor.values())
    rungs = [{"budget": b, "q": q[b], "loss": statistics.mean(cells[b].values()) - base,
              "predicted": ABSOLUTE_EDGES_PREDICTED[q[b]]} for b in sorted(q, reverse=True)]
    for r in rungs:
        r["pass"] = _absolute_edges_rule(r["q"], r["loss"])
    return {"anchor": base, "rungs": rungs,
            "pass": all(r["pass"] for r in rungs if r["pass"] is not None)}


#: The ten small graphs' references, checked against the papers: published GCN,
#: and the graph-free model where one is published (Shchur et al.'s MLP,
#: Platonov et al.'s ResNet). Planetoid is Kipf and Welling's public split.
SMALL_REFERENCES = {
    "cora": (81.5, None), "citeseer": (70.3, None), "pubmed": (79.0, None),
    "coauthor-cs": (91.1, 88.3), "coauthor-physics": (92.8, 88.9),
    "amazon-computers": (82.6, 44.9), "amazon-photo": (91.2, 69.6),
    "roman-empire": (73.69, 65.88), "amazon-ratings": (48.70, 45.90),
    "questions": (76.09, 70.34),
}
AUC_GRAPHS = {"questions", "tolokers"}


def score_small_graphs(results: Path) -> dict:
    """The ten small graphs' bootstrap rules per graph; ``None`` where nothing
    has run."""
    results = Path(results)
    out = {}
    for name, (gcn, graph_free) in SMALL_REFERENCES.items():
        field = "test_roc_auc" if name in AUC_GRAPHS else "test_deployed"
        anchor_path = results / f"{name}_anchor.jsonl"
        edgeless_path = results / f"{name}_edgeless.jsonl"
        anchor = values(anchor_path, field, 100) if anchor_path.exists() else []
        edgeless = values(edgeless_path, field, 100) if edgeless_path.exists() else []
        matches = (abs(statistics.mean(anchor) - gcn) <= SMALL_RULES["anchor_within"]
                   if anchor else None)
        helps = None
        if anchor and edgeless:
            gap = statistics.mean(anchor) - statistics.mean(edgeless)
            helps = gap >= (SMALL_RULES["planetoid_worth"] if graph_free is None
                            else 0.5 * (gcn - graph_free))
        ceilings = []
        for group in ("external", "ward4", "randmatch"):
            ceilings += [r["ceiling_train"] for r in _pure_contraction(
                _dry(results, f"dry_{name}_{group}"))]
        out[name] = {"anchor_matches_published": matches, "edges_help": helps,
                     "ceilings_high": ((min(ceilings) >= SMALL_RULES["min_ceiling"])
                                       if ceilings else None),
                     "anchor": statistics.mean(anchor) if anchor else None,
                     "edgeless": statistics.mean(edgeless) if edgeless else None,
                     "min_ceiling": min(ceilings) if ceilings else None}
    return out


#: The core-arm journals, one per group, as the ladder driver names them.
LADDER_GROUPS = ("del_random", "del_res", "randmatch", "ward4", "external")
#: The nine core arms every rung carries.
LADDER_ARMS = ("Random", "ER", "RandMatch", "Ward4", "Loukas", "JC",
               "Ward4+ER", "Loukas+ER", "JC+ER")


def _arm(row: dict) -> str:
    """The table's name for a row's arm: deletion by sampler, contraction by
    matching, and a mixture as matching + ER."""
    if row["mix"] == 0.0:
        return "ER" if row["deletion"] == "resistance" else "Random"
    name = {"algebraic_jc": "JC", "loukas": "Loukas", "ward": "Ward4",
            "random_matching": "RandMatch"}[row["matching"]]
    return name if row["mix"] == 1.0 else f"{name}+ER"


def _by_seed(path: Path, field: str) -> dict[int, float]:
    out = {}
    for line in Path(path).read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not row.get("error") and row.get(field) is not None:
            out[row["seed"]] = 100 * row[field]
    return out


@functools.lru_cache(maxsize=None)
def _measured_floor(budget_map: str) -> float | None:
    """The measured floor a per-arm budget map placed its targets above, if it
    records one (Flickr's does; ogbn-arxiv's predates the field)."""
    path = Path(budget_map)
    if not path.is_absolute():
        path = RESULTS.parent / path
    return json.loads(path.read_text()).get("measured_floor")


def ladder(results: Path, name: str, field: str) -> dict | None:
    """One graph's ladder in one metric: ``cells[(arm, budget)]`` maps seed
    to points, ``q[budget]`` is the rung's place in the contested interval, and
    the anchor and edgeless graph are by seed too. ``None`` until the ladder is
    complete -- every arm at every rung on every seed the anchor ran -- so a
    session stopped part-way is never scored."""
    results = Path(results)
    paths = [results / f"{name}_{g}.jsonl" for g in LADDER_GROUPS]
    ends = [results / f"{name}_anchor.jsonl", results / f"{name}_edgeless.jsonl"]
    if not all(p.exists() for p in paths + ends):
        return None
    cells: dict[tuple[str, float], dict[int, float]] = defaultdict(dict)
    q = {}
    for path in paths:
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("error") or row.get(field) is None:
                continue
            b = round(row["budget_ratio"], 6)
            cells[(_arm(row), b)][row["seed"]] = 100 * row[field]
            # A row built through a budget map records its target in MEASURED
            # terms while `floor` is the fitted price's, so its rung sits above
            # the map's measured floor (Flickr: 0.8578, not the price's 0.8978).
            floor = (row.get("budget_map") and _measured_floor(row["budget_map"])) or row["floor"]
            q[b] = (row["budget_ratio"] - floor) / (1 - floor)
    anchor = _by_seed(ends[0], field)
    if not q or any(not set(anchor) <= set(cells.get((a, b), {})) for a in LADDER_ARMS for b in q):
        return None
    return {"cells": cells, "q": q, "budgets": sorted(q, reverse=True),
            "anchor": anchor, "edgeless": _by_seed(ends[1], field)}


def _cmp(cells: dict, a: str, b: str, budget: float) -> tuple[float, float]:
    diff, t, _ = paired_t(cells[(a, budget)], cells[(b, budget)])
    return diff, t


def score_small_ladders(results: Path) -> dict:
    """The ten small graphs' ladder rules per graph, in its primary metric;
    ``None`` where the ladder has not run. small-jc-not-below-er: pure JC never
    significantly below pure ER. small-jc-margin-near-floor: at q = 0.01, JC -
    ER at least half of (anchor - edgeless) where that gap is at least 3 points
    (``None`` elsewhere). small-mixture-not-above-jc: JC + ER at mu = 0.5 never
    significantly above pure JC."""
    out = {}
    for name in SMALL_REFERENCES:
        field = "test_roc_auc" if name in AUC_GRAPHS else "test_deployed"
        lad = ladder(results, name, field)
        if lad is None:
            out[name] = None
            continue
        cells, budgets = lad["cells"], lad["budgets"]
        jc_er = {b: _cmp(cells, "JC", "ER", b) for b in budgets}
        mix_jc = {b: _cmp(cells, "JC+ER", "JC", b) for b in budgets}
        gap = statistics.mean(lad["anchor"].values()) - statistics.mean(lad["edgeless"].values())
        tight = jc_er[budgets[-1]][0]
        out[name] = {
            "jc_not_below_er": all(t > -T_CRIT for _, t in jc_er.values()),
            "jc_not_below_er_misses": [(b, *v) for b, v in jc_er.items() if v[1] <= -T_CRIT],
            "jc_margin_near_floor": (None if gap < SMALL_RULES["margin_min_worth"]
                                     else tight >= 0.5 * gap),
            "tight_margin": tight, "gap": gap,
            "mixture_not_above_jc": all(t < T_CRIT for _, t in mix_jc.values()),
            "mixture_not_above_jc_misses": [(b, *v) for b, v in mix_jc.items()
                                            if v[1] >= T_CRIT],
        }
    return out


#: The pure-contraction arms reddit2-fidelity-limited bounds, and the slack
#: each carries.
FIDELITY_LIMITED_ARMS = {"JC": "algebraic_jc", "Loukas": "loukas", "Ward4": "ward"}


def _ceilings(results: Path, name: str) -> dict[tuple[str, float], float]:
    """Each pure-contraction cell's ``ceiling_train`` in points, as trained.
    The graph is built once per cell, so this is one value over the seeds."""
    out: dict[tuple[str, float], list[float]] = defaultdict(list)
    for group in ("ward4", "external", "randmatch"):
        path = Path(results) / f"{name}_{group}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("error") or row.get("mix") != 1.0 or row.get("ceiling_train") is None:
                continue
            out[(_arm(row), round(row["budget_ratio"], 6))].append(100 * row["ceiling_train"])
    return {k: statistics.mean(v) for k, v in out.items()}


def score_reddit2_ladder(results: Path) -> dict | None:
    """Reddit2's ladder rules beyond reddit2-absolute-edges, on the complete
    ladder; ``None`` until it is complete. reddit2-fidelity-limited: every
    pure-contraction cell of JC, Loukas and Ward-4 more than 0.5 points below
    its own ``ceiling_train - s``. reddit2-jc-beats-er: pure JC never
    significantly below pure ER, and ahead by more than 1 point at q = 0.1 and
    more than 10 at q <= 0.03. reddit2-contraction-corner: (a) JC + ER never
    significantly above pure JC; (b) at q <= 0.03 every pure-deletion arm below
    every pure-contraction arm, as a difference of means."""
    lad = ladder(results, "reddit2", "test_deployed")
    if lad is None:
        return None
    cells, budgets = lad["cells"], lad["budgets"]
    ceilings = _ceilings(results, "reddit2")
    q = {b: _rung(lad["q"][b]) for b in budgets}
    fidelity = []
    for arm, matching in FIDELITY_LIMITED_ARMS.items():
        for b in budgets:
            acc = statistics.mean(cells[(arm, b)].values())
            bound = ceilings[(arm, b)] - SLACK[matching]
            fidelity.append({"arm": arm, "budget": b, "q": q[b], "accuracy": acc,
                             "ceiling": ceilings[(arm, b)], "bound": bound,
                             "pass": acc < bound - FIDELITY_MARGIN})
    jc_er = []
    for b in budgets:
        diff, t = _cmp(cells, "JC", "ER", b)
        ok = t > -T_CRIT
        if q[b] == 0.1:
            ok = ok and diff > REDDIT2_JC_LEAD[0.1]
        if q[b] <= NEAR_FLOOR_Q:
            ok = ok and diff > REDDIT2_JC_LEAD[NEAR_FLOOR_Q]
        jc_er.append({"budget": b, "q": q[b], "diff": diff, "t": t, "pass": ok})
    mixture = [{"budget": b, "q": q[b],
                **dict(zip(("diff", "t"), _cmp(cells, "JC+ER", "JC", b)))}
               for b in budgets]
    for r in mixture:
        r["pass"] = r["t"] < T_CRIT
    deletion = [{"budget": b, "q": q[b], "deletion": d, "contraction": c,
                 **dict(zip(("diff", "t"), _cmp(cells, d, c, b)))}
                for b in budgets if q[b] <= NEAR_FLOOR_Q
                for d in ("ER", "Random") for c in ("JC", "Loukas", "Ward4", "RandMatch")]
    for r in deletion:
        r["pass"] = r["diff"] < 0
    return {"fidelity_limited": fidelity,
            "fidelity_limited_pass": all(r["pass"] for r in fidelity),
            "jc_beats_er": jc_er, "jc_beats_er_pass": all(r["pass"] for r in jc_er),
            "mixture_not_above_jc": mixture, "deletion_below_contraction": deletion,
            "contraction_corner_pass": all(r["pass"] for r in mixture) and bool(deletion)
            and all(r["pass"] for r in deletion)}


def _rung(q: float) -> float:
    """The ladder rung a measured q is."""
    return min(ABSOLUTE_EDGES_PREDICTED, key=lambda k: abs(k - q))


def _achieved(results: Path, name: str, budgets: list[float]) -> dict | None:
    """Each arm's achieved runtime ratio per rung, read raw: the median step of
    its cell over the median anchor step of the session it ran in, timed at
    that session's start and end (`<name>_session_<stamp>_{start,end}`). A row
    belongs to the session whose start and end journals bracket its own session
    stamp. ``None`` if any row has no session to be read against."""
    results = Path(results)
    sessions = []
    for start in sorted(results.glob(f"{name}_session_*_start.jsonl")):
        end = start.with_name(start.name.replace("_start.jsonl", "_end.jsonl"))
        if not end.exists():
            continue
        rows = [json.loads(line) for p in (start, end)
                for line in p.read_text().splitlines() if line.strip()]
        rows = [r for r in rows if not r.get("error") and r.get("step_ms")]
        anchor = [r["step_ms"] for r in rows if r.get("budget_ratio") == 1.0]
        stamps = sorted(r["session"] for r in rows)
        if anchor:
            sessions.append((stamps[0], stamps[-1], statistics.median(anchor)))
    steps: dict[tuple[str, float], list[float]] = defaultdict(list)
    for group in LADDER_GROUPS:
        for line in (results / f"{name}_{group}.jsonl").read_text().splitlines():
            row = json.loads(line) if line.strip() else {}
            if row.get("error") or not row.get("step_ms"):
                continue
            own = [t for lo, hi, t in sessions if lo <= row["session"] <= hi]
            if not own:
                return None
            steps[(_arm(row), round(row["budget_ratio"], 6))].append(row["step_ms"] / own[0])
    return {key: statistics.median(v) for key, v in steps.items()}


def score_flickr_ladder(results: Path) -> dict | None:
    """Flickr's rules on its ladder, accuracy; ``None`` until it is complete.
    flickr-anchor-in-range: anchor in 46.2-52.2. flickr-worth-in-range: worth
    (anchor - edgeless) in 2-8. flickr-jc-beats-er: pure JC never significantly
    below pure ER, and at q <= 0.03 ahead by at least half the worth.
    flickr-deletion-reaches-edgeless: at q = 0.01 each deletion arm within 1.0
    of the edgeless graph. flickr-mixture-not-above-jc: JC + ER never
    significantly above pure JC. flickr-deletion-below-contraction: at
    q <= 0.03 every deletion arm below every contraction arm (means).
    flickr-ward-not-above-control: Ward-4 never significantly above the random
    matching from q = 0.2 down. flickr-runtime-on-target: read raw against its
    session's anchor, every arm within 2.0 budget points of its target and the
    arms within 3.0 of each other."""
    lad = ladder(results, "flickr", "test_deployed")
    if lad is None:
        return None
    cells, budgets = lad["cells"], lad["budgets"]
    q = {b: _rung(lad["q"][b]) for b in budgets}
    anchor = statistics.mean(lad["anchor"].values())
    edgeless = statistics.mean(lad["edgeless"].values())
    worth = anchor - edgeless
    mean = lambda arm, b: statistics.mean(cells[(arm, b)].values())  # noqa: E731
    jc_er = []
    for b in budgets:
        diff, t = _cmp(cells, "JC", "ER", b)
        jc_er.append({"q": q[b], "diff": diff, "t": t,
                      "pass": t > -T_CRIT and (q[b] > NEAR_FLOOR_Q or diff >= worth / 2)})
    tight = budgets[-1]
    reach = {arm: mean(arm, tight) - edgeless for arm in ("Random", "ER")}
    mixture = [{"q": q[b], **dict(zip(("diff", "t"), _cmp(cells, "JC+ER", "JC", b)))}
               for b in budgets]
    below = [{"q": q[b], "deletion": d, "contraction": c, "diff": mean(d, b) - mean(c, b)}
             for b in budgets if q[b] <= NEAR_FLOOR_Q
             for d in ("ER", "Random") for c in ("JC", "Loukas", "Ward4", "RandMatch")]
    ward = [{"q": q[b], **dict(zip(("diff", "t"), _cmp(cells, "Ward4", "RandMatch", b)))}
            for b in budgets]
    achieved = _achieved(results, "flickr", budgets)
    runtime = None
    if achieved is not None:
        runtime = []
        for b in budgets:
            got = {arm: achieved[(arm, b)] for arm in LADDER_ARMS}
            runtime.append({"q": q[b], "target": b,
                            "worst": max(abs(100 * (v - b)) for v in got.values()),
                            "spread": 100 * (max(got.values()) - min(got.values()))})
    rule = FLICKR_RULES
    lo, hi = rule["anchor_range"]
    worth_lo, worth_hi = rule["worth_range"]
    return {
        "anchor": anchor, "edgeless": edgeless, "worth": worth,
        "anchor_in_range": lo <= anchor <= hi, "worth_in_range": worth_lo <= worth <= worth_hi,
        "jc_beats_er": jc_er, "jc_beats_er_pass": all(r["pass"] for r in jc_er),
        "deletion_reaches_edgeless": reach,
        "deletion_reaches_edgeless_pass": all(abs(v) <= rule["reach_edgeless"]
                                              for v in reach.values()),
        "mixture_not_above_jc": mixture,
        "mixture_not_above_jc_pass": all(r["t"] < T_CRIT for r in mixture),
        "deletion_below_contraction": below,
        "deletion_below_contraction_pass": bool(below) and all(r["diff"] < 0 for r in below),
        "ward_not_above_control": ward,
        "ward_not_above_control_pass": all(r["t"] < T_CRIT for r in ward
                                           if r["q"] <= rule["ward_from_q"]),
        "runtime_on_target": runtime,
        "runtime_on_target_pass": None if runtime is None else all(
            r["worst"] <= rule["runtime_worst"] and r["spread"] <= rule["runtime_spread"]
            for r in runtime),
    }


def score_tolokers_ladder(results: Path) -> dict | None:
    """tolokers' ladder rules, ROC-AUC unless stated.
    tolokers-deletion-not-below-edgeless: neither deletion arm significantly
    below the edgeless graph at any rung. tolokers-er-beats-jc: ER never
    significantly below JC, and significantly above it at q <= 0.03 in ROC-AUC
    and in accuracy. tolokers-mixture-not-above-er: JC + ER never
    significantly above ER."""
    auc = ladder(results, "tolokers", "test_roc_auc")
    acc = ladder(results, "tolokers", "test_deployed")
    if auc is None or acc is None:
        return None
    cells, budgets, edgeless = auc["cells"], auc["budgets"], auc["edgeless"]
    rungs = []
    for b in budgets:
        er_e = paired_t(cells[("ER", b)], edgeless)[:2]
        rd_e = paired_t(cells[("Random", b)], edgeless)[:2]
        rungs.append({"budget": b, "q": auc["q"][b], "ER-edgeless": er_e,
                      "Random-edgeless": rd_e, "ER-JC": _cmp(cells, "ER", "JC", b),
                      "ER-JC acc": _cmp(acc["cells"], "ER", "JC", b),
                      "JC+ER-ER": _cmp(cells, "JC+ER", "ER", b)})
    near = [r for r in rungs if r["q"] <= NEAR_FLOOR_Q + 1e-9]
    return {
        "rungs": rungs,
        "deletion_not_below_edgeless": all(
            r["ER-edgeless"][1] > -T_CRIT and r["Random-edgeless"][1] > -T_CRIT
            for r in rungs),
        "er_never_below_jc": all(r["ER-JC"][1] > -T_CRIT for r in rungs),
        "er_above_jc_near_floor": bool(near) and all(
            r["ER-JC"][1] >= T_CRIT and r["ER-JC acc"][1] >= T_CRIT for r in near),
        "mixture_not_above_er": all(r["JC+ER-ER"][1] < T_CRIT for r in rungs),
    }


def _present(results: Path, *names: str) -> bool:
    return all((Path(results) / n).exists() for n in names)


def score_reddit2_edgeless(results: Path) -> dict | None:
    """reddit2-edgeless-matches-reddit: Reddit2's edgeless accuracy within
    ``max_diff`` points of Reddit's, Welch |t| below ``t_crit``; ``None`` until
    both edgeless graphs have run."""
    results = Path(results)
    if not _present(results, "reddit2_edgeless.jsonl", "edgeless_reddit.jsonl"):
        return None
    a = values(results / "reddit2_edgeless.jsonl", "test_deployed", 100)
    b = values(results / "edgeless_reddit.jsonl", "test_deployed", 100)
    diff, t = welch(a, b)
    rule = {"max_diff": 0.10, "t_crit": WELCH_T}
    return {**rule, "reddit2": statistics.mean(a), "reddit": statistics.mean(b),
            "diff": diff, "t": t,
            "pass": abs(diff) <= rule["max_diff"] and abs(t) < rule["t_crit"]}


def score_reddit2_memory_floor(results: Path) -> dict | None:
    """reddit2-memory-floor: Reddit's memory fit at Reddit2's size gives a
    minimum reachable budget within ``floor_tolerance`` of ``predicted_floor``,
    and both measured endpoint peaks lie within ``peak_tolerance`` (relative)
    of ``predicted_peaks``; ``None`` until the fit and both endpoints exist."""
    results = Path(results)
    cal = results / "memory_calibration_reddit2.json"
    if not (cal.exists() and _present(results, "reddit2_anchor.jsonl", "reddit2_edgeless.jsonl")):
        return None
    c = json.loads(cal.read_text())["datasets"]["reddit2 gcn hidden256 depth2"]["coefficients"]
    n, m = REDDIT2_SIZE
    full = c["per_node_mb"] * n + c["per_edge_mb"] * m + c["const_mb"]
    floor = (c["per_node_mb"] * n + c["const_mb"]) / full
    peaks = (statistics.median(values(results / "reddit2_anchor.jsonl", "train_peak_mb")),
             statistics.median(values(results / "reddit2_edgeless.jsonl", "train_peak_mb")))
    rule = {"predicted_floor": 0.8338, "floor_tolerance": 0.003,
            "predicted_peaks": (1675.9, 1397.3), "peak_tolerance": 0.005}
    ok = (abs(floor - rule["predicted_floor"]) <= rule["floor_tolerance"]
          and all(abs(peak / predicted - 1) <= rule["peak_tolerance"]
                  for peak, predicted in zip(peaks, rule["predicted_peaks"])))
    return {**rule, "nodes": n, "edges": m, "floor": floor, "peaks": peaks, "pass": ok}


def score_reddit2_anchor(results: Path) -> dict | None:
    """reddit2-anchor-below-reddit: Reddit2's uncompressed accuracy inside
    ``range`` and below Reddit's, Welch t below ``-t_crit``; ``None`` until
    both anchors have run."""
    results = Path(results)
    if not _present(results, "reddit2_anchor.jsonl", "uncompressed_reddit_10seed.jsonl"):
        return None
    a = values(results / "reddit2_anchor.jsonl", "test_deployed", 100)
    rule = {"range": (93.55, 94.99), "t_crit": WELCH_T}
    inside = bracket(a, *rule["range"])
    diff, t = welch(a, values(results / "uncompressed_reddit_10seed.jsonl", "test_deployed", 100))
    return {**rule, "mean": inside["mean"], "in_range": inside["pass"], "diff": diff, "t": t,
            "pass": inside["pass"] and t < -rule["t_crit"]}


def score_tolokers_anchor(results: Path) -> dict | None:
    """tolokers-anchor-in-range: the uncompressed ROC-AUC inside ``range``;
    ``None`` until the anchor has run."""
    results = Path(results)
    if not _present(results, "tolokers_anchor.jsonl"):
        return None
    rule = {"range": (79.64, 87.64)}
    v = bracket(values(results / "tolokers_anchor.jsonl", "test_roc_auc", 100), *rule["range"])
    return {**rule, "mean": v["mean"], "pass": v["pass"]}


def score_tolokers_edgeless(results: Path) -> dict | None:
    """tolokers-edgeless-below-anchor: the edgeless ROC-AUC inside ``range``
    and at least ``min_gap`` points below the uncompressed graph's; ``None``
    until both have run."""
    results = Path(results)
    if not _present(results, "tolokers_anchor.jsonl", "tolokers_edgeless.jsonl"):
        return None
    anchor = values(results / "tolokers_anchor.jsonl", "test_roc_auc", 100)
    rule = {"range": (68.95, 76.95), "min_gap": 5.0}
    v = bracket(values(results / "tolokers_edgeless.jsonl", "test_roc_auc", 100), *rule["range"])
    gap = statistics.mean(anchor) - v["mean"]
    return {**rule, "mean": v["mean"], "anchor": statistics.mean(anchor), "gap": gap,
            "in_range": v["pass"], "pass": v["pass"] and gap >= rule["min_gap"]}


def main() -> int:
    holds = {True: "HOLDS", False: "MISSED"}
    print("Reddit2")
    v = score_reddit2_edgeless(RESULTS)
    if v is not None:
        print(f"  reddit2-edgeless-matches-reddit edgeless {v['reddit2']:.3f} vs "
              f"Reddit's {v['reddit']:.3f}: {v['diff']:+.3f}, t {v['t']:+.2f} -> "
              f"{holds[v['pass']]}")
    else:
        print("  reddit2-edgeless-matches-reddit not run yet")
    v = score_reddit2_memory_floor(RESULTS)
    if v is not None:
        (peak_full, peak_none), (want_full, want_none) = v["peaks"], v["predicted_peaks"]
        print(f"  reddit2-memory-floor floor {v['floor']:.4f} ({v['predicted_floor']:.4f}), "
              f"peaks {peak_full:.1f} ({want_full:.1f}) and {peak_none:.1f} ({want_none:.1f}) "
              f"MB -> {holds[v['pass']]}")
    else:
        print("  reddit2-memory-floor not run yet")
    v = score_reddit2_anchor(RESULTS)
    if v is not None:
        lo, hi = v["range"]
        print(f"  reddit2-anchor-below-reddit anchor {v['mean']:.3f} in [{lo:.2f}, {hi:.2f}], "
              f"{v['diff']:+.3f} vs Reddit (t {v['t']:+.2f}) -> {holds[v['pass']]}")
    else:
        print("  reddit2-anchor-below-reddit not run yet")
    table, revisit = reddit2_ceilings(RESULTS)
    if table:
        print("  ceilings for the Reddit2 predictions (points; bound = ceiling - s):")
        for r in sorted(table, key=lambda r: (r["matching"], -r["budget"])):
            bound = "" if r["bound"] is None else f"  bound {r['bound']:.2f}"
            print(f"    {r['matching']:16s} {r['budget']:.4f}  ceiling {r['ceiling']:.2f}{bound}")
        print("  reddit2-contraction-corner revisit (a pure-JC ceiling below 98.0): "
              f"{'YES' if revisit else 'no'}")
    else:
        print("  ladder dry run not run yet")
    edges = score_reddit2_absolute_edges(RESULTS)
    if edges is None:
        print("  reddit2-absolute-edges not run yet (needs every rung of the ER arm)")
    else:
        print(f"  reddit2-absolute-edges, pure ER against the anchor {edges['anchor']:.2f} "
              f"(points; committed absolute / relative alternative):")
        for r in edges["rungs"]:
            rule = {True: "ok", False: "MISS", None: "no rule"}[r["pass"]]
            print(f"    q {r['q']:<4} {r['budget']:.4f}  {r['loss']:+7.2f}   predicted "
                  f"{r['predicted'][0]:+6.2f} / {r['predicted'][1]:+6.2f}   {rule}")
        print(f"  reddit2-absolute-edges -> {'HOLDS' if edges['pass'] else 'MISSED'}")
    reddit2 = score_reddit2_ladder(RESULTS)
    if reddit2 is None:
        print("  reddit2-fidelity-limited, reddit2-jc-beats-er, reddit2-contraction-corner "
              "not run yet (need the whole ladder)")
    else:
        word = {True: "HOLDS", False: "MISSED"}
        print("  reddit2-fidelity-limited, pure contraction more than 0.5 below "
              "ceiling_train - s (points):")
        for r in reddit2["fidelity_limited"]:
            print(f"    {r['arm']:6s} q {r['q']:<4} accuracy {r['accuracy']:.2f}  ceiling "
                  f"{r['ceiling']:.2f}  bound {r['bound']:.2f}  below it by "
                  f"{r['bound'] - r['accuracy']:+.2f}  {'ok' if r['pass'] else 'MISS'}")
        print(f"  reddit2-fidelity-limited -> {word[reddit2['fidelity_limited_pass']]}")
        print("  reddit2-jc-beats-er, JC - ER (paired):")
        for r in reddit2["jc_beats_er"]:
            print(f"    q {r['q']:<4} {r['budget']:.4f}  {r['diff']:+7.2f} (t {r['t']:+.1f})  "
                  f"{'ok' if r['pass'] else 'MISS'}")
        print(f"  reddit2-jc-beats-er -> {word[reddit2['jc_beats_er_pass']]}")
        print("  reddit2-contraction-corner (a), JC + ER - JC (paired), never "
              "significantly above:")
        for r in reddit2["mixture_not_above_jc"]:
            print(f"    q {r['q']:<4} {r['budget']:.4f}  {r['diff']:+.2f} (t {r['t']:+.1f})  "
                  f"{'ok' if r['pass'] else 'MISS'}")
        print("  reddit2-contraction-corner (b), at q <= 0.03 every deletion arm below "
              "every contraction arm:")
        for r in reddit2["deletion_below_contraction"]:
            print(f"    q {r['q']:<4} {r['deletion']:6s} - {r['contraction']:9s} {r['diff']:+7.2f} "
                  f"(t {r['t']:+.0f})  {'ok' if r['pass'] else 'MISS'}")
        print(f"  reddit2-contraction-corner -> {word[reddit2['contraction_corner_pass']]}")

    print("\ntolokers")
    v = score_tolokers_anchor(RESULTS)
    if v is not None:
        lo, hi = v["range"]
        print(f"  tolokers-anchor-in-range anchor ROC-AUC {v['mean']:.2f} in [{lo:.2f}, {hi:.2f}] "
              f"-> {holds[v['pass']]}")
    else:
        print("  tolokers-anchor-in-range not run yet")
    v = score_tolokers_edgeless(RESULTS)
    if v is not None:
        lo, hi = v["range"]
        print(f"  tolokers-edgeless-below-anchor edgeless ROC-AUC {v['mean']:.2f} in "
              f"[{lo:.2f}, {hi:.2f}], {v['gap']:.2f} below the anchor (>= {v['min_gap']:g}) -> "
              f"{holds[v['pass']]}")
    else:
        print("  tolokers-edgeless-below-anchor not run yet")
    verdict = score_tolokers_ceilings(RESULTS)
    if verdict["gaps"]:
        for matching, budget, gap in verdict["gaps"]:
            print(f"    {matching:16s} {budget:.4f}  ceiling minus control {gap:+.2f}")
        print(f"  tolokers-ceilings-match-control within 2 points: "
              f"{verdict['within_2_points']}; all below 0.90 at "
              f"{verdict['tightest']}: {verdict['tightest_below_0.90']} -> "
              f"{'HOLDS' if verdict['pass'] else 'MISSED'}; mix revisit: "
              f"{'YES' if verdict['revisit_mix'] else 'no'}")
    else:
        print("  tolokers-ceilings-match-control not run yet")
    tolokers = score_tolokers_ladder(RESULTS)
    if tolokers is None:
        print("  ladder not run yet")
    else:
        for r in tolokers["rungs"]:
            print(f"    {r['budget']:.4f}  ER-edgeless {r['ER-edgeless'][0]:+.2f} "
                  f"(t {r['ER-edgeless'][1]:+.1f})  Random-edgeless {r['Random-edgeless'][0]:+.2f} "
                  f"(t {r['Random-edgeless'][1]:+.1f})  ER-JC {r['ER-JC'][0]:+.2f} "
                  f"(t {r['ER-JC'][1]:+.1f}), accuracy {r['ER-JC acc'][0]:+.2f} "
                  f"(t {r['ER-JC acc'][1]:+.1f})  JC+ER-ER {r['JC+ER-ER'][0]:+.2f} "
                  f"(t {r['JC+ER-ER'][1]:+.1f})")
        word = {True: "HOLDS", False: "MISSED"}
        print(f"  tolokers-deletion-not-below-edgeless "
              f"{word[tolokers['deletion_not_below_edgeless']]}; tolokers-er-beats-jc "
              f"never below {word[tolokers['er_never_below_jc']]}, significantly above at "
              f"q <= 0.03 {word[tolokers['er_above_jc_near_floor']]}; "
              f"tolokers-mixture-not-above-er {word[tolokers['mixture_not_above_er']]}")

    print("\nthe ten small graphs, where deletion has almost no range")
    word = {True: "holds", False: "MISSED", None: "not run"}
    for name, v in score_small_graphs(RESULTS).items():
        ref = SMALL_REFERENCES[name][0]
        anchor = "" if v["anchor"] is None else f" anchor {v['anchor']:.2f} (GCN {ref})"
        edgeless = "" if v["edgeless"] is None else f" edgeless {v['edgeless']:.2f}"
        ceiling = "" if v["min_ceiling"] is None else f" min ceiling {v['min_ceiling']:.4f}"
        print(f"  {name:17s} small-anchor-matches-published "
              f"{word[v['anchor_matches_published']]:8s} small-edges-help "
              f"{word[v['edges_help']]:8s} small-ceilings-high "
              f"{word[v['ceilings_high']]:8s}{anchor}{edgeless}{ceiling}")
    print("  ladders (small-jc-not-below-er: JC never below ER; small-jc-margin-near-floor: "
          "JC - ER at q = 0.01 against half the graph's worth; small-mixture-not-above-jc: "
          "JC + ER never above JC):")
    for name, v in score_small_ladders(RESULTS).items():
        if v is None:
            print(f"  {name:17s} ladder not run yet")
            continue
        margin = ("n/a" if v["jc_margin_near_floor"] is None
                  else word[v["jc_margin_near_floor"]])
        misses = "".join(f"  small-jc-not-below-er miss {b:.6f} {d:+.2f} (t {t:+.1f})"
                         for b, d, t in v["jc_not_below_er_misses"])
        misses += "".join(f"  small-mixture-not-above-jc miss {b:.6f} {d:+.2f} (t {t:+.1f})"
                          for b, d, t in v["mixture_not_above_jc_misses"])
        print(f"  {name:17s} small-jc-not-below-er {word[v['jc_not_below_er']]:8s} "
              f"small-jc-margin-near-floor {margin:8s} "
              f"({v['tight_margin']:+.2f} vs {v['gap'] / 2:+.2f}) "
              f"small-mixture-not-above-jc {word[v['mixture_not_above_jc']]:8s}{misses}")

    print("\nFlickr")
    flickr = score_flickr_ladder(RESULTS)
    if flickr is None:
        print("  ladder not run yet")
        return 0
    word = {True: "HOLDS", False: "MISSED", None: "not scored (no session anchor)"}
    print(f"  flickr-anchor-in-range anchor {flickr['anchor']:.2f} in [46.2, 52.2] -> "
          f"{word[flickr['anchor_in_range']]}")
    print(f"  flickr-worth-in-range worth {flickr['worth']:+.2f} "
          f"(edgeless {flickr['edgeless']:.2f}) in [2, 8] -> {word[flickr['worth_in_range']]}")
    print(f"  flickr-jc-beats-er, JC - ER (paired; at q <= 0.03 at least "
          f"{flickr['worth'] / 2:.2f}):")
    for r in flickr["jc_beats_er"]:
        print(f"    q {r['q']:<4} {r['diff']:+.2f} (t {r['t']:+.1f})  {'ok' if r['pass'] else 'MISS'}")
    print(f"  flickr-jc-beats-er -> {word[flickr['jc_beats_er_pass']]}")
    print("  flickr-deletion-reaches-edgeless, deletion minus edgeless at q = 0.01: "
          + ", ".join(f"{a} {v:+.2f}" for a, v in flickr["deletion_reaches_edgeless"].items())
          + f" -> {word[flickr['deletion_reaches_edgeless_pass']]}")
    print("  flickr-mixture-not-above-jc, JC + ER - JC: " + ", ".join(
        f"q {r['q']} {r['diff']:+.2f} (t {r['t']:+.1f})" for r in flickr["mixture_not_above_jc"])
        + f" -> {word[flickr['mixture_not_above_jc_pass']]}")
    below = flickr["deletion_below_contraction"]
    print(f"  flickr-deletion-below-contraction, at q <= 0.03 deletion below contraction by "
          f"{-max(r['diff'] for r in below):.2f} to {-min(r['diff'] for r in below):.2f}"
          f" -> {word[flickr['deletion_below_contraction_pass']]}")
    print("  flickr-ward-not-above-control, Ward-4 - random matching: " + ", ".join(
        f"q {r['q']} {r['diff']:+.2f} (t {r['t']:+.1f})" for r in flickr["ward_not_above_control"])
        + f" -> {word[flickr['ward_not_above_control_pass']]} (rule from q = 0.2 down)")
    if flickr["runtime_on_target"] is not None:
        print("  flickr-runtime-on-target, raw achieved runtime against the session's anchor: "
              + ", ".join(f"q {r['q']} worst {r['worst']:.2f} spread {r['spread']:.2f}"
                          for r in flickr["runtime_on_target"]))
    print(f"  flickr-runtime-on-target -> {word[flickr['runtime_on_target_pass']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
