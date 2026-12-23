"""Fit the training-step time model from readings the sweeps already took.

The runtime twin of :mod:`scripts.calibrate_memory`, and it exists for the same
reason that one does: **fit the loss you report**.

`scripts/calibrate.py` fits a FORWARD-ONLY layer microbenchmark --
``torch.sparse.mm(s, x @ w)``, no loss, no backward, no optimiser -- and
`scripts/gnn.py` refits it locally in ``|V|``, sums it across the network and
prices the budget with it. What the thesis matches on and reports is the median
steady-state full-batch TRAINING step. The two differ in a way that is not a
constant factor:

*   the selected layer variant carries ``t0 = 0``, while a real training step
    carries graph-independent work (the optimiser update and the parameter
    gradients) that survives the deletion of every edge, priced at zero; on
    ogbn-arxiv GCN depth 2 the step with every edge deleted still takes
    28.0 ms of the uncompressed 38.2 ms;
*   the per-node to per-edge price ratio is 9.23 under the layer model at
    depth 2 against 19.7 measured on training steps, so the layer model
    undervalues removing a node, relative to removing an edge, by about a
    factor of two.

Contraction removes nodes and deletion removes edges, so that second error is
not noise around a matched budget: priced by the layer model, contraction
overshoots its required saving and runs under its target, handicapped at
nominally equal cost rather than favoured, and the effect is monotone in
``mix``. Every affected arm still sat inside ``epsilon = 0.10`` measured as a
distance from its own target, which is why the sweeps never flagged it: that
tolerance bounds each arm against the target, not the two arms against each
other. ``--audit`` reports the between-arm quantity instead, as a plain ratio
of measured step times.

No new measurement is needed. ``scripts/gnn.py`` has always journalled
``step_ms`` beside the node and edge counts, so the existing results files are
a calibration set of over a thousand points.

    .venv/bin/python scripts/calibrate_runtime.py
    .venv/bin/python scripts/calibrate_runtime.py --audit
    .venv/bin/python scripts/calibrate_runtime.py /path/to/other_machine_run.json

ON A SECOND MACHINE, take the sources as arguments rather than editing the list
below, and remember that this model cannot be fitted from the sweep it prices:
carry the previous session's coefficients in and verify with ``--audit``
afterwards. Readings from two machines are refused rather than pooled -- a
budget is a model of one GPU, so a pooled fit describes neither.

TWO THINGS THIS SCRIPT WILL NOT PRETEND AWAY.

*Sessions.* Fits are kept per source file, because one file is one sweep is one
session, and ratios within a session are what a budget needs. Sessions that
measure the uncompressed graph directly agree closely (ogbn-arxiv GCN depth 2:
38.2 to 38.6 ms across five sessions); every source's uncompressed step is
reported, so a disagreement between sources is visible.

*Extrapolation.* A runtime-budget ladder that never trains on the uncompressed
graph is extrapolating when its fit reports an uncompressed step time or a
minimum reachable budget. That is flagged per fit, and a directly measured
uncompressed reading in the same file is reported beside it wherever one
exists. The minimum reachable budget in particular is a headline number and
must not be quoted off an extrapolation.

Because pricing has to happen before a sweep produces any ``step_ms``, this
model cannot be fitted from the sweep it prices. The workable protocol is to
carry a previous session's coefficients into the sweep and then verify with
``--audit`` afterwards; a run whose arms disagree is repriced, not reinterpreted.

EXCLUDED BY DESIGN: ``gnn_reddit.json``. It was recorded while the sparse
backward pass still materialised the transposed operator. Removing that
transpose changed the backward pass, so it changed step time as well as peak
memory, and the file is at hidden 128 rather than 256 besides.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hgc import cost, env  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_sources import by_device, refuse_mixed, resolve  # noqa: E402
from phase1 import budget_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

#: Post-spmm-fix sources only. See the module docstring for why
#: ``gnn_reddit.json`` is absent and must stay absent. Memory-budget sweeps are
#: included deliberately: their graphs were built to hit memory targets, so
#: their node and edge counts move along a different direction than a
#: runtime-budget ladder's, and having both directions is what makes the
#: per-node and per-edge terms separately identifiable at all.
SOURCES = [
    "gnn_arxiv_purity.json",
    "gnn_reddit_runtime.json",
    "gnn_reddit_purity.json",
    "gnn_reddit_memory.json",
    "gnn_reddit_memory_tight.json",
    "baselines_reddit_memory.json",
    "ablation_cap_reddit.json",
    "mem_uncompressed_arxiv.json",
    "mem_floor_arxiv.json",
    "mem_uncompressed_reddit.json",
    # Both runtime endpoints for ogbn-arxiv, uncompressed and all-edges-deleted,
    # in ONE session each and run in both budget orders as a thermal control.
    # Without a file that pairs them the arxiv runtime floor could only be
    # extrapolated. The two orders agree to
    # 0.34% at depth 2 and 1.02% at depth 4.
    "floor_arxiv_fwd.json",
    "floor_arxiv_rev.json",
    # The same session again with two intermediate deletion rungs, so the
    # deletion arm's ACHIEVED ratio can be read against a same-session anchor
    # instead of a fitted one. This is what showed the miss is not only between
    # arms but on each arm's own target.
    "floor_arxiv_ladder.json",
    # The identifiability sweep: budgets 1.0/0.8/0.6/0.5 at
    # mixes 0/0.5/1, one session per depth. Contraction arms move |V| and
    # deletion arms move |E|, and budget 1.0 anchors the uncompressed graph, so
    # this is the first source that is neither extrapolating nor collinear --
    # which is what a price the solver can trust actually requires.
    "price_arxiv_d2.json",
    "price_arxiv_d4.json",
    # The headline ogbn-arxiv runtime ladder, re-measured post-fix with its own
    # uncompressed anchor (three seeds; only the timings needed remeasuring).
    # This is what `gnn_arxiv_headline.json` should be read as, for runtime.
    "ladder_arxiv_gcn_d2.json",
    # Reversed mix order, same session: contraction is the cheaper arm whether
    # it runs first or last, so the ordering is physical rather than positional.
    "order_arxiv_rev.json",
    # Post-fix timings for the arms `gnn_arxiv_transfer.json` covered before the
    # fix, each with its own uncompressed anchor: GraphSAGE at both depths, and
    # the GCN depth-4 rung at budget 0.70 that `price_arxiv_d4.json` omits.
    # Its GraphSAGE step times, like `transfer_measured_arxiv_sage*`, predate
    # the transpose-free mean aggregator (`models._MeanSpMM`): the forward
    # before it built the operator's transpose every step. Never pool them
    # with a GraphSAGE timing taken after it.
    "ladder_arxiv_sage.json",
    "ladder_arxiv_gcn_d4_b07.json",
    # The first Reddit sweep to carry an uncompressed run, so its arms' achieved
    # ratios can be checked against a clock rather than against the price.
    "reddit_runtime_anchor.json",
]

#: Files recorded while the backward pass of a sparse-dense product still
#: materialised ``S^T``; ``models.spmm`` now reuses the symmetric operator. The
#: gradients are identical either way -- ``S`` is symmetric so ``S^T = S``, and
#: asymmetric operators are handed an explicit transpose -- so ACCURACIES from
#: those files remain valid and were checked to be so, cell by cell, to within
#: seed noise. STEP TIMES are not: the transpose cost scales with the retained
#: edge count, and contraction arms retain more edges than deletion arms at the
#: same budget, so the transposing backward taxed the contraction arm
#: specifically. On ogbn-arxiv that inverted which family looks cheaper --
#: contraction reads 9% SLOWER than deletion under the transposing backward and
#: 13% FASTER under the symmetric one, on identical graphs. Such a file is
#: therefore unusable here even though it remains usable elsewhere.
EXCLUDED = {
    "gnn_reddit.json": "recorded under the transposing sparse backward; "
                       "different backward, and hidden 128 rather than 256",
    "gnn_arxiv_headline.json": "recorded under the transposing sparse backward. "
                               "Accuracies valid, step times are not",
    "gnn_arxiv_transfer.json": "recorded under the transposing sparse backward. "
                               "Same: accuracies valid, step times are not",
}

#: Class counts, needed only to price the incumbent layer model on the same
#: configuration so the two can be compared. The last layer emits these.
CLASSES = {"ogbn-arxiv": 40, "reddit": 41, "reddit2": 41, "flickr": 7}

#: The shared price every recorded runtime-budget sweep reads. It is rewritten
#: whole from the sources given, so fitting one new dataset into it would drop
#: every configuration those sources do not cover -- the hazard
#: `calibrate_memory.py` had for Reddit2. A new dataset's price goes to its own
#: file (`--out results/runtime_calibration_flickr.json`), which `gnn.py`
#: reads through `--runtime-calibration`.
SHARED_OUT = RESULTS / "runtime_calibration.json"


def load(names: list[str]) -> tuple[list[dict], dict[str, dict]]:
    """Every ``(configuration, graph, step_ms)`` reading in the given files.

    The blobs come back too because the fit has to know which machine took the
    readings, not only which file holds them.
    """
    out: list[dict] = []
    blobs: dict[str, dict] = {}
    for name in names:
        path = resolve(name)
        if not path.exists():
            print(f"skipping {name}: not present", file=sys.stderr)
            continue
        blob = json.loads(path.read_text())
        blobs[str(name)] = blob
        for row in blob["rows"]:
            if row.get("error") or "step_ms" not in row:
                continue
            out.append({
                "dataset": blob["dataset"], "arch": row["arch"],
                "hidden": blob["hidden"], "depth": row["depth"],
                "n": row["n_nodes"], "m": row["n_edges"],
                "y": row["step_ms"], "src": str(name),
                "n_original": blob["nodes"], "m_original": blob["edges"],
                "dim": blob.get("dim", 128),
                # Which budget this sweep was MATCHED on. Absent in every
                # journal written before the field existed, and `gnn.py`
                # defaults to runtime, so absent means runtime.
                "front": blob.get("budget_on") or "runtime",
                "peak_mb": row.get("train_peak_mb"),
                "budget_ratio": row.get("budget_ratio"), "mix": row.get("mix"),
                "matching": row.get("matching"), "deletion": row.get("deletion"),
            })
    return out, blobs


def direct_readings(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Directly measured uncompressed and all-edges-deleted steps, by configuration.

    These are the only ground truth for a minimum reachable budget, and they live in
    two-row files (``mem_uncompressed_*``, ``mem_floor_*``) that are far too
    small to fit three coefficients. Collected separately so a fit that
    extrapolates to the uncompressed graph can be reported beside the one
    measurement that did not have to.

    Keyed WITHOUT the source file, so a reading from another session is still
    surfaced -- carrying its own source, because on a laptop GPU that caveat
    travels with the number.
    """
    seen: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        key = (r["dataset"], r["arch"], r["hidden"], r["depth"])
        if r["n"] == r["n_original"] and r["m"] == r["m_original"]:
            kind = "uncompressed"
        elif r["m"] == 0 and r["n"] == r["n_original"]:
            kind = "all_edges_deleted"
        else:
            continue
        seen[(*key, kind, r["src"])].append(r["y"])

    # One entry per (configuration, kind, source), median over its seeds. A
    # bare-graph arm swept at ten seeds is ten readings of one graph, and
    # listing them individually buries the one line that matters.
    out: dict[tuple, list[dict]] = defaultdict(list)
    for (dataset, arch, hidden, depth, kind, src), vals in seen.items():
        out[(dataset, arch, hidden, depth)].append(
            {"kind": kind, "step_ms": statistics.median(vals),
             "seeds": len(vals), "source": src})
    return out


def measured_floor_from_direct(readings: list[dict]) -> dict | None:
    """The floor as a pure measurement, when both endpoints exist.

    Only meaningful when the two readings come from the SAME source file: the
    floor is a ratio of two step times, and pairing an uncompressed step from a
    fast session with a bare-graph step from a slow one produces a number that
    describes neither. Returns ``None`` rather than a cross-session ratio.
    """
    for a in readings:
        if a["kind"] != "uncompressed":
            continue
        for b in readings:
            if b["kind"] == "all_edges_deleted" and b["source"] == a["source"]:
                return {"floor": b["step_ms"] / a["step_ms"],
                        "uncompressed_ms": a["step_ms"],
                        "bare_ms": b["step_ms"], "source": a["source"]}
    return None


def collapse(rows: list[dict]) -> list[tuple[int, int, float]]:
    """One point per distinct graph, median over its seeds.

    Ten seeds of one configuration are ten readings of the same ``(|V|, |E|)``,
    so feeding them in individually would weight that graph tenfold and let the
    most densely sampled rung dominate the fit.
    """
    by_graph: dict[tuple[int, int], list[float]] = defaultdict(list)
    for r in rows:
        by_graph[(r["n"], r["m"])].append(r["y"])
    return [(n, m, statistics.median(v)) for (n, m), v in by_graph.items()]


def incumbent(layer_cal: dict, n: int, dataset: str, hidden: int, depth: int,
              dim: int):
    """The price ``gnn.py`` currently budgets with, for comparison.

    It is the LOCALLY refitted layer model, not the globally selected one:
    ``gnn.py`` calls ``budget_model(cal, n, 1.7)`` and the two differ enough to
    change a reported floor, so comparing against the global fit would compare
    against something the study never used.
    """
    base, _ = budget_model(layer_cal, n, 1.7)
    return cost.model_cost_fn(base, d_in=dim, hidden=hidden,
                              n_classes=CLASSES.get(dataset, 40), depth=depth)


def audit(rows: list[dict]) -> list[dict]:
    """Between-arm disagreement on the budget each sweep was matched on.

    ``epsilon`` is declared as a relative distance from target, per arm. That is
    not the quantity a matched comparison needs: two arms can each sit 5% from
    target on opposite sides, pass individually, and differ from each other by
    10%.

    Each sweep is audited on ITS OWN budget. A memory-matched ladder makes no
    claim about runtime and its arms differ in step time by up to 244% by
    construction, which is a fact about the two budgets rather than a defect;
    auditing it on runtime would manufacture an alarming number out of a
    correct experiment. So the compared quantity is ``step_ms`` for a
    runtime-matched sweep and ``train_peak_mb`` for a memory-matched one.

    Reported as a plain RATIO between the extreme mixes. That needs no fitted
    model and no uncompressed reference, so it cannot inherit an extrapolation
    error from either -- if the arms were matched, the ratio is 1.
    """
    quantity = {"runtime": ("step_ms", "y"), "memory": ("peak_mb", "peak_mb")}
    groups: dict[tuple, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["mix"] is None or r["budget_ratio"] is None:
            continue
        field = quantity.get(r["front"], ("step_ms", "y"))[1]
        if r.get(field) is None:
            continue
        key = (r["src"], r["dataset"], r["arch"], r["hidden"], r["depth"],
               r["matching"], r["deletion"], r["budget_ratio"], r["front"])
        groups[key][r["mix"]].append(r[field])

    out: list[dict] = []
    for key, by_mix in groups.items():
        if len(by_mix) < 2:
            continue
        med = {mix: statistics.median(v) for mix, v in by_mix.items()}
        lo, hi = min(med), max(med)
        if med[lo] <= 0:
            continue
        src, dataset, arch, hidden, depth, matching, deletion, budget, front = key
        out.append({
            "source": src, "dataset": dataset, "arch": arch, "hidden": hidden,
            "depth": depth, "matching": matching, "deletion": deletion,
            "budget": budget, "front": front,
            "matched_on": quantity.get(front, ("step_ms",))[0],
            "by_mix": {str(k): round(v, 3) for k, v in sorted(med.items())},
            "mix_low": lo, "mix_high": hi,
            "ratio_high_over_low": med[hi] / med[lo],
            "excess_pct": 100 * (med[hi] / med[lo] - 1),
            "favours": "contraction" if med[hi] > med[lo] else "deletion",
        })

    # The same runs appear in more than one summary file: a sweep resumed from
    # an earlier journal rewrites every completed row into its own `--out`. Two
    # rows agreeing to three decimals on every arm are that, not two sessions
    # that happened to agree, and listing both doubles the report.
    deduped: dict[tuple, dict] = {}
    for a in out:
        ident = (a["dataset"], a["arch"], a["hidden"], a["depth"], a["front"],
                 a["matching"], a["deletion"], a["budget"],
                 tuple(sorted(a["by_mix"].items())))
        keep = deduped.setdefault(ident, a)
        keep.setdefault("also_in", [])
        if keep is not a and a["source"] not in keep["also_in"]:
            keep["also_in"].append(a["source"])
    return sorted(deduped.values(), key=lambda z: -abs(z["excess_pct"]))


def on_target(rows: list[dict]) -> list[dict]:
    """Each arm's ACHIEVED ratio against its own target, measured.

    The between-arm audit asks whether the arms match each other. This asks the
    prior question: does either arm hit the number on the axis? It needs a
    same-session uncompressed anchor, so it only reports where a source file
    contains one -- which is exactly why those runs were made.

    On ogbn-arxiv GCN depth 2 the answer is no by a wide margin: pure deletion
    labelled budget 0.60 runs at 0.762 of the uncompressed step and labelled
    0.80 runs at 0.884. The budget axis of a runtime-budget deletion curve is
    mislabelled, not merely noisy, and by more than the gap between the arms.
    """
    out: list[dict] = []
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["src"], r["dataset"], r["arch"], r["hidden"], r["depth"],
                r["front"])].append(r)

    for key, members in groups.items():
        src, dataset, arch, hidden, depth, front = key
        if front != "runtime":
            continue
        anchor = [r["y"] for r in members
                  if r["n"] == r["n_original"] and r["m"] == r["m_original"]]
        if not anchor:
            continue
        t0 = statistics.median(anchor)
        cells: dict[tuple, list[float]] = defaultdict(list)
        for r in members:
            if r["budget_ratio"] is None or r["budget_ratio"] >= 1.0:
                continue
            cells[(r["budget_ratio"], r["mix"])].append(r["y"])
        for (budget, mix), vals in sorted(cells.items()):
            achieved = statistics.median(vals) / t0
            out.append({
                "source": src, "dataset": dataset, "arch": arch,
                "hidden": hidden, "depth": depth, "budget": budget, "mix": mix,
                "anchor_ms": t0, "achieved": achieved,
                "miss_points": 100 * (achieved - budget),
            })
    return sorted(out, key=lambda z: -abs(z["miss_points"]))


def build_parser() -> argparse.ArgumentParser:
    """The step-time calibration's command-line options."""
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*", default=SOURCES,
                    help="results files to fit from. A bare name is looked up "
                         "under results/; anything with a separator is a path, "
                         "which is how a second machine's readings get in "
                         "without being copied here. Defaults to the RTX 4060 "
                         "Laptop GPU's list")
    ap.add_argument("--out", type=Path, default=SHARED_OUT)
    ap.add_argument("--layer-calibration", type=Path,
                    default=RESULTS / "calibration.json",
                    help="the incumbent forward-layer fit, for comparison only")
    ap.add_argument("--audit", action="store_true",
                    help="also report, per budget, how far the arms disagree "
                         "in MEASURED step time -- the between-arm quantity "
                         "epsilon never bounded")
    ap.add_argument("--report-threshold", type=float, default=1.0,
                    help="only print audit rows whose arms disagree by more "
                         "than this percentage")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.out.resolve() == SHARED_OUT.resolve() and list(args.sources) != SOURCES:
        print(f"FATAL: {SHARED_OUT.name} is the shared price and is rewritten whole "
              f"from the sources given; these are not its source list, so writing "
              f"it would drop every configuration they do not cover. Pass --out "
              f"for a new dataset's own file, or add the sources to SOURCES.",
              file=sys.stderr)
        return 2

    rows, blobs = load(args.sources)
    if not rows:
        print("FATAL: no step_ms readings found; run a gnn.py sweep first",
              file=sys.stderr)
        return 1

    grouped = by_device(blobs)
    conflict = refuse_mixed(grouped)
    if conflict:
        print(f"FATAL: {conflict}", file=sys.stderr)
        return 2

    layer_cal = None
    if args.layer_calibration.exists():
        layer_cal = json.loads(args.layer_calibration.read_text())
    else:
        print(f"note: {args.layer_calibration} absent; skipping the "
              f"comparison against the incumbent price", file=sys.stderr)

    out: dict = {
        "sources": [str(s) for s in args.sources], "excluded": EXCLUDED,
        # which machine the READINGS were taken on, which is what the
        # coefficients describe -- not the machine running this fit
        "readings_from": grouped,
        "environment": env.capture(),
        "fitted_on": "median steady-state full-batch training step "
                     "(forward, loss, backward, optimiser update)",
        "datasets": {}, "per_source": {}, "audit": [],
    }

    direct = direct_readings(rows)

    # ── one fit per (configuration, source file) ────────────────────────────
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["arch"], r["hidden"], r["depth"], r["src"])].append(r)

    for key in sorted(groups):
        dataset, arch, hidden, depth, src = key
        members = groups[key]
        pts = collapse(members)
        if len(pts) < 3:
            continue
        label = f"{dataset} {arch} hidden{hidden} depth{depth}"
        fitted = cost.fit_step([p[2] for p in pts], [(p[0], p[1]) for p in pts])
        n0, m0 = members[0]["n_original"], members[0]["m_original"]
        span_n = (min(p[0] for p in pts), max(p[0] for p in pts))
        span_m = (min(p[1] for p in pts), max(p[1] for p in pts))
        extrapolates = m0 > span_m[1] or n0 > span_n[1]
        t0 = fitted.model(n0, m0)

        record = {
            "dataset": dataset, "arch": arch, "hidden": hidden, "depth": depth,
            "source": src,
            "coefficients": {"per_node": fitted.model.per_node,
                             "per_edge": fitted.model.per_edge,
                             "const": fitted.model.const},
            "median_ape": fitted.median_ape, "worst_ape": fitted.worst_ape,
            "n_points": fitted.n_points, "condition": fitted.condition,
            "weakly_identified": fitted.weakly_identified,
            "uncompressed_step_ms": t0,
            "uncompressed_extrapolated": bool(extrapolates),
            "const_share": fitted.model.const / t0 if t0 > 0 else float("nan"),
            "measured_floor": cost.step_floor(fitted.model, n0, m0),
            "validity_domain": {
                "n": list(span_n), "m": list(span_m),
                "note": "full-batch training, median steady-state step, "
                        "one machine and one session",
            },
        }

        if layer_cal is not None:
            price = incumbent(layer_cal, n0, dataset, hidden, depth,
                              members[0]["dim"])
            b = price(0, 0, members[0]["dim"])
            pn = price(1, 0, members[0]["dim"]) - b
            pe = price(0, 1, members[0]["dim"]) - b
            record["layer_model"] = {
                "per_node": pn, "per_edge": pe, "const": b,
                "ratio": pn / pe if pe else None,
                "floor": (price(n0, 0, members[0]["dim"])
                          / price(n0, m0, members[0]["dim"])),
            }
            # NNLS clamps a term to exactly zero where the design cannot
            # support it, which is the honest outcome on a ladder whose node
            # and edge counts move together. A ratio is then undefined rather
            # than infinite, and reporting it as either would be worse than
            # not reporting it at all.
            if fitted.model.per_edge > 0 and fitted.model.per_node > 0 and pe:
                record["measured_ratio"] = fitted.model.per_node / fitted.model.per_edge
                record["node_overvalued_by"] = (pn / pe) / record["measured_ratio"]

        out["per_source"].setdefault(label, []).append(record)

    # Selection order, and the order matters. A WEAKLY IDENTIFIED fit is never
    # shipped as a price, however well it predicts: pure deletion holds |V|
    # fixed, so a deletion-only ladder cannot separate the per-node from the
    # per-edge term at all, and `compress` recovers exactly those two by unit
    # differences to decide how much of the saving each family must deliver. A
    # fit that predicts a ladder perfectly and splits it arbitrarily would
    # mislead the solver in precisely the way this whole script exists to stop.
    # Only then prefer a fit that reached the uncompressed graph, then the one
    # with the most points. Where fits still tie, the first by source file name
    # is taken: for the depth-2 GCN on ogbn-arxiv that is
    # `ladder_arxiv_gcn_d2.json`, ahead of `price_arxiv_d2.json`.
    for label, siblings in out["per_source"].items():
        chosen = min(siblings,
                     key=lambda r: (r["weakly_identified"],
                                    r["uncompressed_extrapolated"],
                                    -r["n_points"]))
        key = (chosen["dataset"], chosen["arch"], chosen["hidden"],
               chosen["depth"])
        chosen = dict(chosen)
        chosen["direct_readings"] = direct.get(key, [])
        chosen["directly_measured_floor"] = measured_floor_from_direct(
            direct.get(key, []))
        out["datasets"][label] = chosen

    # ── report ──────────────────────────────────────────────────────────────
    for label, record in sorted(out["datasets"].items()):
        siblings = out["per_source"][label]
        print(f"\n{label}")
        view = cost.StepFit(
            model=cost.StepTimeModel(**record["coefficients"]),
            median_ape=record["median_ape"], worst_ape=record["worst_ape"],
            n_points=record["n_points"], condition=record["condition"],
            weakly_identified=record["weakly_identified"])
        print(f"  {view.summary()}")
        print(f"  from {record['source']}, fitted over "
              f"|E| {record['validity_domain']['m'][0]:,}-"
              f"{record['validity_domain']['m'][1]:,}")

        tag = " (EXTRAPOLATED)" if record["uncompressed_extrapolated"] else ""
        print(f"  uncompressed step {record['uncompressed_step_ms']:.2f} ms{tag}, "
              f"of which {100 * record['const_share']:.1f}% is graph-independent")

        if "layer_model" in record:
            lm = record["layer_model"]
            print(f"  minimum reachable budget: fitted {record['measured_floor']:.4f}{tag}"
                  f"   incumbent layer price {lm['floor']:.4f}")
        if record["uncompressed_extrapolated"]:
            print("  NOTE: no source for this configuration both reaches the "
                  "uncompressed graph and\n        varies |V| enough to "
                  "identify the node term. Pure deletion holds |V| fixed, so "
                  "a\n        trustworthy price needs one ladder carrying "
                  "contraction arms AND an\n        uncompressed run in the "
                  "same session. Until then: coefficients from this\n        "
                  "fit, floor from the direct measurement below.")

        dm = record["directly_measured_floor"]
        if dm is not None:
            print(f"  minimum reachable budget, MEASURED end to end: {dm['floor']:.4f} "
                  f"({dm['bare_ms']:.2f} / {dm['uncompressed_ms']:.2f} ms, "
                  f"{dm['source']}). This is the number to quote.")
        elif record["direct_readings"]:
            for r in record["direct_readings"]:
                print(f"  direct reading: {r['kind']} {r['step_ms']:.2f} ms "
                      f"[{r['source']}] -- no same-session pair, so no "
                      f"end-to-end floor")
            if "node_overvalued_by" in record and not record["weakly_identified"]:
                # The key keeps its recorded name: it holds the layer price's
                # per-node/per-edge ratio as a fraction of the measured one.
                share = record["node_overvalued_by"]
                verdict = (f"undervalued about {1 / share:.1f}x" if 0 < share < 1
                           else f"overvalued about {share:.1f}x")
                print(f"  per-node/per-edge: measured "
                      f"{record['measured_ratio']:.2f} vs layer price "
                      f"{lm['ratio']:.2f}  -> node removal {verdict} "
                      f"(layer ratio {share:.2f} of measured)")
            elif record["weakly_identified"]:
                print("  per-node/per-edge not reported: the design cannot "
                      "separate the terms at this conditioning")

        if len(siblings) > 1:
            steps = [s["uncompressed_step_ms"] for s in siblings]
            spread = (max(steps) - min(steps)) / min(steps)
            print(f"  {len(siblings)} sessions: "
                  + ", ".join(f"{s['uncompressed_step_ms']:.1f} ms"
                              + ("*" if s["uncompressed_extrapolated"] else "")
                              + f" ({s['source']})" for s in siblings))
            if spread > 0.10:
                # Do NOT read this as a session effect without checking which
                # values are extrapolated. On ogbn-arxiv GCN depth 2 this
                # printed 36% and was blamed on thermal drift; the truth was
                # that a ladder truncated at budget 0.6 extrapolates to 52.1 ms
                # where the graph actually runs at 38.2. Directly measured
                # uncompressed steps in sessions far apart agree to 0.4%.
                starred = any(s["uncompressed_extrapolated"] for s in siblings)
                print(f"  WARNING: sources disagree by {100 * spread:.0f}% on "
                      f"the uncompressed step."
                      + ("  Values marked * are EXTRAPOLATED from a ladder that "
                         "never reached the uncompressed graph, which is the "
                         "first thing to suspect -- not the sessions."
                         if starred else
                         "  All values are direct measurements, so this is a "
                         "genuine session effect."))

    if args.audit:
        out["audit"] = audit(rows)
        print("\n\nBETWEEN-ARM DISAGREEMENT AT NOMINALLY EQUAL BUDGET")
        print("Each sweep audited on the budget it was matched on. Ratio "
              "between the extreme\nmixes; if the arms were matched this is 1. "
              "No fitted model, no reference run.\n")
        for front in ("runtime", "memory"):
            rowsf = [a for a in out["audit"] if a["front"] == front]
            if not rowsf:
                continue
            unit = "ms" if front == "runtime" else "MB"
            shown = [a for a in rowsf if abs(a["excess_pct"]) >= args.report_threshold]
            print(f"  --- {front}-matched sweeps, compared on "
                  f"{rowsf[0]['matched_on']} ---")
            for a in shown:
                arms = "  ".join(f"mix {k}: {v:>9.2f} {unit}"
                                 for k, v in a["by_mix"].items())
                print(f"  {a['dataset']:11s} {a['arch']:5s} d{a['depth']} "
                      f"budget {a['budget']:.2f}  {arms}")
                print(f"      mix {a['mix_high']} uses {a['excess_pct']:+.2f}% "
                      f"more than mix {a['mix_low']}, favouring "
                      f"{a['favours']}   [{a['source']}]")
            worst = max((abs(a["excess_pct"]) for a in rowsf), default=0.0)
            print(f"  {len(shown)} of {len(rowsf)} configurations exceed "
                  f"{args.report_threshold:.1f}%; worst {worst:.2f}%\n")

        out["on_target"] = on_target(rows)
        if out["on_target"]:
            print("\nON-TARGET CHECK, runtime budget, against a same-session "
                  "uncompressed anchor")
            print("Does the arm hit the number on its own axis? Only reported "
                  "where the source\nfile contains an uncompressed run.\n")
            for a in out["on_target"]:
                print(f"  {a['dataset']:11s} {a['arch']:5s} d{a['depth']} "
                      f"mix {a['mix']:.2f}  nominal {a['budget']:.2f}  ->  "
                      f"measured {a['achieved']:.4f}   "
                      f"({a['miss_points']:+.1f} budget points)   "
                      f"[{a['source']}]")
            worst = max(abs(a["miss_points"]) for a in out["on_target"])
            print(f"\n  worst miss {worst:.1f} budget points against a declared "
                  f"tolerance of 10.0\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
