"""Print the thesis tables that no other report prints, from the run records.

    python scripts/report_tables.py --table tab:floors
    python scripts/report_tables.py --list

Each table is computed from the records under results/ and printed at the
precision the thesis gives it, one plain-text table per label. Three
reports read the datasets themselves: ``tab:datasets`` for the node, edge,
feature, class and split counts, ``design-permutation`` for the permutation
check of ``tab:design``, and ``homophily`` for the adjusted homophily the
thesis quotes. A thesis value that no record carries is named on its own line
instead of being printed as a number.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarise_baselines import load, paired_t  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

NAMES = {"ogbn-arxiv": "ogbn-arxiv", "reddit": "Reddit"}


# ── reading ─────────────────────────────────────────────────────────────────


def journal(stem: str) -> list[dict]:
    """Error-free rows of results/STEM.jsonl, with the older field defaults filled."""
    return [r for r in load([RESULTS / f"{stem}.jsonl"]) if not r.get("error")]


def document(stem: str) -> dict:
    """The summary file results/STEM.json."""
    return json.loads((RESULTS / f"{stem}.json").read_text())


def cells(stems: list[str], where: dict, field: str = "test_deployed",
          scale: float = 100.0, budget_on: str | None = None) -> dict[float, dict[int, float]]:
    """Budget to seed to value; where two journals hold a budget, the first listed wins."""
    out: dict[float, dict[int, float]] = {}
    for stem in stems:
        found: dict[float, dict[int, float]] = defaultdict(dict)
        for r in journal(stem):
            if r.get(field) is None or any(r.get(k) != v for k, v in where.items()):
                continue
            if budget_on is not None and r.get("budget_on") != budget_on:
                continue
            found[round(r["budget_ratio"], 4)][r["seed"]] = scale * r[field]
        for b, seeds in found.items():
            out.setdefault(b, seeds)
    return out


def rows_at(stems: list[str], where: dict) -> dict[float, list[dict]]:
    """Budget to the accuracy-bearing rows of one arm; the first journal holding a budget wins."""
    out: dict[float, list[dict]] = {}
    for stem in stems:
        found: dict[float, list[dict]] = defaultdict(list)
        for r in journal(stem):
            if r.get("test_deployed") is None or any(r.get(k) != v for k, v in where.items()):
                continue
            found[round(r["budget_ratio"], 4)].append(r)
        for b, rs in found.items():
            out.setdefault(b, rs)
    return out


def mean(seeds: dict[int, float]) -> float:
    return st.mean(seeds.values())


def device(doc: dict) -> str:
    """The GPU a record's readings were taken on, as its environment names it."""
    return doc["environment"]["device_name"].replace("NVIDIA GeForce ", "")


# ── printing ────────────────────────────────────────────────────────────────


def show(title: str, header: list[str], rows: list[list], notes: list[str] = ()) -> None:
    """One plain-text table: aligned columns, then any notes."""
    print(title)
    body = [[str(x) for x in row] for row in [header, *rows]]
    widths = [max(len(row[i]) for row in body if i < len(row)) for i in range(len(header))]
    for row in body:
        print("  " + "  ".join(x.ljust(w) for x, w in zip(row, widths)).rstrip())
    for note in notes:
        print("  " + note)
    print()


def signed(x: float, digits: int = 2) -> str:
    return f"{x:+.{digits}f}"


def degree(nodes: int, edges: int) -> str:
    """Average degree without the self-loop, as the thesis prints it."""
    d = 2 * edges / nodes
    return f"{d:.1f}" if d < 100 else f"{d:.0f}"


def t_value(t: float) -> str:
    """A t statistic, to one decimal below 20 and to the unit above."""
    return f"{t:.1f}" if abs(t) < 20 else f"{t:.0f}"


# ── minimum reachable budgets ───────────────────────────────────────────────

#: Records holding both endpoints of pure deletion, the uncompressed graph and
#: the graph with every edge deleted. A budget is the ratio of the two, read
#: from the first record that holds both in one session.
FLOOR_SOURCES = ["floor_arxiv_fwd", "floor_arxiv_rev", "mem_uncompressed_arxiv",
                 "mem_floor_arxiv", "mem_uncompressed_reddit"]


def measured_floors() -> dict[tuple[str, int], dict]:
    """(dataset, depth) to pure deletion's measured minimum reachable budgets, GCN at width 256."""
    out: dict[tuple[str, int], dict] = {}
    for stem in FLOOR_SOURCES:
        doc = document(stem)
        ends: dict[int, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in doc["rows"]:
            if r.get("error") or r["arch"] != "gcn" or r["n_nodes"] != doc["nodes"]:
                continue
            if r["n_edges"] == doc["edges"]:
                ends[r["depth"]]["full"].append(r)
            elif r["n_edges"] == 0:
                ends[r["depth"]]["bare"].append(r)
        for depth, e in sorted(ends.items()):
            key = (doc["dataset"], depth)
            if key in out or not (e["full"] and e["bare"]) or doc["hidden"] != 256:
                continue

            def ratio(field: str) -> float:
                return (st.median(r[field] for r in e["bare"])
                        / st.median(r[field] for r in e["full"]))

            out[key] = {"runtime": ratio("step_ms"), "memory": ratio("train_peak_mb"),
                        "nodes": doc["nodes"], "edges": doc["edges"], "dim": doc["dim"],
                        "source": stem, "device": device(doc)}
    return out


def table_floors() -> None:
    floors = measured_floors()
    rows = [[f"{NAMES[ds]}, depth {depth}", degree(f["nodes"], f["edges"]),
             f"{f['runtime']:.4f}", f"{f['memory']:.4f}", f["device"], f["source"]]
            for (ds, depth), f in sorted(floors.items())]
    show("tab:floors -- measured minimum reachable budgets of pure deletion, GCN at width 256",
         ["configuration", "average degree", "runtime b_min", "memory b_min", "GPU", "record"],
         rows, ["Each b_min is the all-edges-deleted reading over the uncompressed one, "
                "both from the record named."])


def table_datasets() -> None:
    import datasets as D

    floors = measured_floors()
    columns = []
    for name in ("ogbn-arxiv", "reddit"):
        edge_index, n, x = D.load(name)
        y, masks = D.load_task(name, n)
        used = floors[(name, 2)]["dim"]
        width = x.shape[1]
        columns.append({
            "nodes": f"{n}", "edges": f"{edge_index.shape[1]}",
            "degree": degree(n, edge_index.shape[1]),
            "features": f"{used}" if used == width else f"{used} of {width}",
            "classes": f"{int(y.unique().numel())}",
            "split": " / ".join(f"{int(masks[k].sum())}" for k in ("train", "valid", "test")),
            "memory": f"{floors[(name, 2)]['memory']:.4f}",
            "runtime": f"{floors[(name, 2)]['runtime']:.4f}",
        })
    labels = [("nodes", "nodes"), ("edges", "undirected edges"), ("degree", "average degree"),
              ("features", "features used"), ("classes", "classes"),
              ("split", "train / validation / test"), ("memory", "deletion b_min, memory"),
              ("runtime", "deletion b_min, runtime")]
    show("tab:datasets -- statistics of the two calibration datasets",
         ["statistic", "ogbn-arxiv", "Reddit"],
         [[label] + [c[key] for c in columns] for key, label in labels],
         ["Graph statistics from the datasets; each b_min from tab:floors at depth 2."])


# ── budget agreement ────────────────────────────────────────────────────────

#: The Reddit memory-budget journals of the RTX 3090 checked together for
#: binding, 720 runs.
MEMORY_BINDING = ["ladder_reddit_memory_3090", "crossing_reddit_memory_3090",
                  "baselines_loukas_3090", "baselines_loukas_capped_3090",
                  "crossing_reddit_long_3090"]


def table_binding() -> None:
    import clock_audit

    # Memory: the uncompressed peak each run implies, and each configuration's
    # measured peak against the one the RTX 3090 memory model predicts for it.
    runs = [r for stem in MEMORY_BINDING for r in journal(stem) if r.get("train_peak_mb")]
    implied = [r["train_peak_mb"] / r["budget_ratio"] for r in runs]
    spread = 100 * (max(implied) - min(implied)) / min(implied)
    fit = document("memory_calibration_cluster")["datasets"]["reddit gcn hidden256 depth2"]
    c = fit["coefficients"]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        groups[(r["budget_ratio"], r["mix"], r.get("matching"), r.get("deletion"),
                r.get("size_cap"))].append(r)
    departure = [100 * abs(st.mean(c["const_mb"] + c["per_node_mb"] * r["n_nodes"]
                                   + c["per_edge_mb"] * r["n_edges"] for r in g)
                           / st.mean(r["train_peak_mb"] for r in g) - 1)
                 for g in groups.values()]

    # Runtime on Reddit: each arm's median step against the same-session anchor.
    anchor_rows = [r for r in journal("reddit_runtime_anchor") if r["budget_ratio"] == 1.0]
    anchor = st.median(r["step_ms"] for r in anchor_rows)
    reddit: dict[float, dict[float, float]] = defaultdict(dict)
    steps: dict[tuple, list[float]] = defaultdict(list)
    for r in journal("reddit_runtime_anchor"):
        if r["budget_ratio"] != 1.0:
            steps[(r["budget_ratio"], r["mix"])].append(r["step_ms"])
    for (b, mix), v in steps.items():
        reddit[b][mix] = st.median(v) / anchor
    reddit_rows = [[f"{b:.2f}"] + [signed(100 * (reddit[b][m] - b), 1) for m in sorted(reddit[b])]
                   + [f"{100 * (max(reddit[b].values()) - min(reddit[b].values())):.1f}"]
                   for b in sorted(reddit, reverse=True)]
    reddit_worst = max(abs(100 * (v - b)) for b, arms in reddit.items() for v in arms.values())

    # Runtime on ogbn-arxiv: the comparison block's session, read raw.
    session = [r for stem in clock_audit.SESSION for r in clock_audit.load(stem)]
    arxiv = clock_audit.ratios(session)
    budgets = sorted({b for _, b in arxiv}, reverse=True)
    arxiv_rows, between = [], {}
    for b in budgets:
        got = [raw for (a, bb), (raw, _, _) in arxiv.items() if bb == b]
        between[b] = 100 * (max(got) - min(got))
        arxiv_rows.append([f"{b:.2f}", f"{len(got)}",
                           f"{max(abs(100 * (x - b)) for x in got):.2f}", f"{between[b]:.2f}"])
    arxiv_worst = max(abs(100 * (raw - b)) for (_, b), (raw, _, _) in arxiv.items())
    dspar = clock_audit.ratios(clock_audit.load("comparison_arxiv_dspar"))
    dspar_worst = max(abs(100 * (raw - b)) for (_, b), (raw, _, _) in dspar.items())
    tightest = budgets[-1]
    above = max(v for b, v in between.items() if b != tightest)

    show("tab:binding -- memory, Reddit on the RTX 3090",
         ["runs", "implied uncompressed peak (MB)", "spread", "configurations",
          "median departure", "worst departure"],
         [[f"{len(runs)}", f"{min(implied):.1f} to {max(implied):.1f}", f"{spread:.3f}%",
           f"{len(departure)}", f"{st.median(departure):.2f}%", f"{max(departure):.2f}%"]],
         ["The implied peak is the training peak over the achieved ratio; a departure is a "
          "configuration's mean measured peak against the memory model's prediction."])
    show(f"tab:binding -- runtime, Reddit, against a same-session anchor of {anchor:.2f} ms",
         ["budget", "deletion (points)", "contraction (points)", "between arms (points)"],
         reddit_rows, [f"worst arm {reddit_worst:.1f} budget points"])
    show("tab:binding -- runtime, ogbn-arxiv, per-arm budget map, read raw",
         ["budget", "arms", "worst arm (points)", "between arms (points)"], arxiv_rows,
         [f"worst arm {arxiv_worst:.2f} budget points ({dspar_worst:.2f} with DSpar, "
          f"in its own session); between arms {between[tightest]:.2f} at {tightest:.2f}, "
          f"at most {above:.2f} above it (under {math.ceil(above)})"])


# ── coarseners and caps ─────────────────────────────────────────────────────

LADDER = [0.90, 0.80, 0.70, 0.60, 0.56, 0.52, 0.51]
WARD = (["ladder_reddit_memory_3090"], {"matching": "ward", "mix": 1.0})
WARD4 = (["cap4_reddit_memory_3090"], {"matching": "ward", "mix": 1.0})
WARD64 = (["cap64_reddit_memory_3090"], {"matching": "ward", "mix": 1.0})
LV = (["baselines_loukas_3090"], {"matching": "loukas", "mix": 1.0})


def table_external_coarsener() -> None:
    ward, ward4, lv = (rows_at(*arm) for arm in (WARD, WARD4, LV))

    def acc(rs: list[dict]) -> dict[int, float]:
        return {r["seed"]: 100 * r["test_deployed"] for r in rs}

    rows = []
    for b in LADDER:
        gain, t4, _ = paired_t(acc(lv[b]), acc(ward4[b]))
        _, tw, _ = paired_t(acc(lv[b]), acc(ward[b]))
        rows.append([f"{b:.2f}", f"{mean(acc(ward[b])):.2f}", f"{mean(acc(ward4[b])):.2f}",
                     f"{mean(acc(lv[b])):.2f}", signed(gain),
                     f"{max(r['cluster_max'] for r in ward[b])} / "
                     f"{max(r['cluster_max'] for r in lv[b])}",
                     f"{st.mean(r['ceiling_train'] for r in ward[b]):.4f} / "
                     f"{st.mean(r['ceiling_train'] for r in lv[b]):.4f}",
                     t_value(tw), t_value(t4)])
    show("tab:external-coarsener -- pure contraction at matched peak memory, Reddit, RTX 3090",
         ["b", "Ward (%)", "Ward-4 (%)", "LV (%)", "LV - Ward-4 (points)",
          "c_max, Ward / LV", "C_tr, Ward / LV", "t vs Ward", "t vs Ward-4"], rows,
         ["Means over ten paired seeds; the difference is paired."])


def table_cap() -> None:
    ward, ward4, ward64 = (cells(*arm) for arm in (WARD, WARD4, WARD64))
    rows = []
    for b in LADDER:
        gain, _, _ = paired_t(ward4[b], ward[b])
        rows.append(["Reddit", f"{b:.2f}", f"{mean(ward4[b]):.2f}",
                     f"{mean(ward64[b]):.2f}" if b in ward64 else "..",
                     f"{mean(ward[b]):.2f}", signed(gain)])
    cap4 = cells(["cap_train_arxiv_4"], {"matching": "ward", "mix": 1.0})
    shipped = cells(["cap_train_arxiv_14111"], {"matching": "ward", "mix": 1.0})
    for b in sorted(cap4, reverse=True):
        gain, _, _ = paired_t(cap4[b], shipped[b])
        rows.append(["ogbn-arxiv", f"{b:.2f}", f"{mean(cap4[b]):.2f}", "..",
                     f"{mean(shipped[b]):.2f}", signed(gain)])
    show("tab:cap -- pure-contraction accuracy of Ward by cluster-size cap",
         ["dataset", "b", "cap 4 (%)", "cap 64 (%)", "shipped cap (%)",
          "cap 4 - shipped (points)"], rows,
         ["Reddit at matched peak memory, ogbn-arxiv at measured runtime; the shipped cap is "
          "|V|/12; '..' marks an unmeasured cell."])


#: Steered against unsteered Ward at each cap: (dataset, cap, steered, unsteered, budgets).
STEERING = [
    ("Reddit", "shipped", "reddit_steering_cap19413_4060", "reversal_cap19413_reddit", (0.50, 0.30)),
    ("Reddit", "cap 4", "reddit_steering_cap4_4060", "reversal_cap4_reddit", (0.50, 0.30)),
    ("ogbn-arxiv", "shipped", "arxiv_steering_cap14111_4060", "ladder_cap14111_arxiv", (0.80, 0.60)),
    ("ogbn-arxiv", "cap 4", "arxiv_steering_cap4_4060", "ladder_cap4_arxiv", (0.80, 0.60)),
]


def steering_cells() -> dict[tuple, dict]:
    """(dataset, cap, budget, mix) to the steering gain, its t, and the ceilings and slacks."""
    out = {}
    for dataset, cap, steered, plain, budgets in STEERING:
        arms = {}
        for stem, steer in ((steered, True), (plain, False)):
            by: dict[tuple, list[dict]] = defaultdict(list)
            for r in journal(stem):
                if (r.get("test_deployed") is None or r["matching"] != "ward"
                        or r["mix"] not in (0.5, 1.0) or (r["impurity_weight"] > 0) != steer):
                    continue
                by[(round(r["budget_ratio"], 2), r["mix"])].append(r)
            arms[steer] = by
        for b in budgets:
            for mix in (1.0, 0.5):
                s, p = arms[True][(b, mix)], arms[False][(b, mix)]
                gain, t, n = paired_t({r["seed"]: 100 * r["test_deployed"] for r in s},
                                      {r["seed"]: 100 * r["test_deployed"] for r in p})
                out[(dataset, cap, b, mix)] = {
                    "gain": gain, "t": t, "n": n,
                    "ceiling": 100 * (st.mean(r["ceiling_train"] for r in s)
                                      - st.mean(r["ceiling_train"] for r in p)),
                    "slack": [100 * st.mean(r["ceiling_train"] - r["test_deployed"] for r in rs)
                              for rs in (p, s)]}
    return out


def table_steering() -> None:
    found = steering_cells()
    rows = []
    for dataset, budgets in (("Reddit", (0.50, 0.30)), ("ogbn-arxiv", (0.80, 0.60))):
        for b in budgets:
            for mix in (1.0, 0.5):
                shipped, cap4 = found[(dataset, "shipped", b, mix)], found[(dataset, "cap 4", b, mix)]
                fmt = "{:.2f}" if dataset == "Reddit" else "{:.1f}"
                rows.append([dataset, f"{b:.2f}", f"{mix:.1f}", signed(shipped["gain"]),
                             signed(cap4["gain"]), t_value(cap4["t"]), signed(cap4["ceiling"]),
                             " -> ".join(fmt.format(x) for x in cap4["slack"])])
    runs = 2 * sum(v["n"] for v in found.values())
    show("tab:steering -- accuracy gain from ceiling steering of Ward",
         ["dataset", "b", "mu", "gain, shipped", "gain, cap 4", "t, cap 4",
          "dC_tr, cap 4", "slack s, cap 4"], rows,
         [f"Steered minus unsteered at identical budget and share, paired over ten seeds; "
          f"{runs} runs. Slack is training ceiling minus accuracy, unsteered -> steered; "
          f"gains and ceilings in points."])


# ── propagation proxy ───────────────────────────────────────────────────────

MIXES = (0.0, 0.25, 0.5, 0.75, 1.0)


def proxy_cells(stem: str, arm: str, lifting: str = "degree", depth: int = 8,
                field: str = "propagation_error") -> dict[tuple, list[float]]:
    """(budget, mix) to one proxy measure of every seed of one arm."""
    out: dict[tuple, list[float]] = defaultdict(list)
    for c in document(stem)["configs"]:
        if c["arm"] == arm:
            out[(round(c["budget_ratio"], 2), c["mix"])].append(
                c["depth"][lifting][depth - 1][field])
    return out


def table_proxy() -> None:
    sources = [("ogbn-arxiv", "phase1_arxiv_measured"), ("Reddit", "phase1_reddit_mass")]
    for field, digits, title in (("propagation_error", 4, "relative propagation error"),
                                 ("cka", 3, "CKA")):
        rows = []
        for dataset, stem in sources:
            found = proxy_cells(stem, "ward", field=field)
            for b in sorted({b for b, _ in found}, reverse=True):
                rows.append([dataset, f"{b:.2f}"]
                            + [f"{st.mean(found[(b, m)]):.{digits}f}" for m in MIXES])
        show(f"tab:proxy -- {title} at depth 8 against the contraction share",
             ["dataset", "b"] + [f"mu = {m:g}" for m in MIXES], rows)
    notes = []
    for dataset, stem in sources:
        comps = defaultdict(list)
        for c in document(stem)["configs"]:
            if c["arm"] == "ward" and c["mix"] in (0.0, 1.0):
                comps[(c["mix"], round(c["budget_ratio"], 2))].append(c["connectivity"]["components"])
        deletion = [st.mean(v) for (m, _), v in comps.items() if m == 0.0]
        contraction = sorted({x for (m, _), v in comps.items() if m == 1.0 for x in v})
        seeds = len(next(iter(comps.values())))
        notes.append(f"{dataset}: {seeds} seed(s) a cell; pure deletion has {min(deletion):.0f} "
                     f"to {max(deletion):.0f} components, pure contraction "
                     f"{' or '.join(map(str, contraction))}")
    show("tab:proxy -- connectivity", ["note"], [[n] for n in notes])


def table_design() -> None:
    unit = "phase1_arxiv"            # unit-loop quotient, the first merge orders
    mass = "phase1_arxiv_mass"       # Galerkin (mass) quotient
    measured = "phase1_arxiv_measured"
    rows = []

    # The coarse operator: the random merge order builds the identical graph
    # under both quotients at each seed, so the two differ in the operator only.
    first = {}
    for stem in (unit, mass):
        for c in document(stem)["configs"]:
            if c["arm"] == "random" and c["mix"] == 1.0 and c["seed"] == 0:
                first[(stem, round(c["budget_ratio"], 2))] = c
    for b in (0.80, 0.60):
        u, m = first[(unit, b)], first[(mass, b)]
        same = (u["n_nodes"], u["n_edges"]) == (m["n_nodes"], m["n_edges"])
        seeds = [proxy_cells(s, "random")[(b, 1.0)] for s in (unit, mass)]
        rows.append(["coarse operator, unit-loop -> Galerkin", f"{b:.2f}",
                     f"{u['depth']['degree'][7]['propagation_error']:.4f} -> "
                     f"{m['depth']['degree'][7]['propagation_error']:.4f}",
                     f"{len(seeds[0])} and {len(seeds[1])} seeds "
                     f"{st.mean(seeds[0]):.4f} -> {st.mean(seeds[1]):.4f}; "
                     f"identical graph: {'yes' if same else 'no'}"])

    # Restriction and lifting, Ward under the Galerkin quotient.
    avg, iso = proxy_cells(mass, "ward", "mean"), proxy_cells(mass, "ward", "degree")
    rows.append(["lifting, averaging -> degree-isometric", "0.90",
                 f"{st.mean(avg[(0.9, 1.0)]):.1f} -> {st.mean(iso[(0.9, 1.0)]):.5f}",
                 f"pure deletion {st.mean(avg[(0.9, 0.0)]):.3f} and "
                 f"{st.mean(iso[(0.9, 0.0)]):.3f}"])

    # Merge order on the measured training-step axis.
    rnd, ward = proxy_cells(measured, "random"), proxy_cells(measured, "ward")
    for b in (0.90, 0.76):
        rows.append(["merge order, flat random -> multi-depth Ward", f"{b:.2f}",
                     f"{st.mean(rnd[(b, 1.0)]):.4f} -> {st.mean(ward[(b, 1.0)]):.4f}",
                     "pure contraction"])

    # Deletion sampler: uniform random against redundancy-weighted Gumbel top-k.
    rnd, red = proxy_cells(unit, "random"), proxy_cells(unit, "heuristic")
    for b in (0.80, 0.70):
        rows.append(["deletion sampler, random -> redundancy", f"{b:.2f}",
                     f"{st.mean(rnd[(b, 0.0)]):.4f} -> {st.mean(red[(b, 0.0)]):.4f}",
                     "pure deletion"])
    show("tab:design -- design decisions on ogbn-arxiv, depth-8 relative propagation error",
         ["decision", "b", "rejected -> adopted", "detail"], rows,
         ["Not in the run records: the open-loop allocation's achieved budgets (0.70 and "
          "0.80 aimed). The permutation check of effective rank and CKA reads the dataset: "
          "--table design-permutation."])


#: Random node permutations of the design table's permutation check.
PERMUTATIONS = 5
#: Propagation depth of the linear proxy.
PROXY_DEPTH = 8


def table_design_permutation() -> None:
    """Permuting node identity on ogbn-arxiv: effective rank cannot see it, CKA can."""
    import datasets as D
    import torch

    from hgc import metrics
    from hgc.graphs import Graph
    from hgc.propagate import normalised_adjacency, propagate

    edge_index, n, x = D.load("ogbn-arxiv")
    g = Graph(edge_index, x, n)
    h = propagate(normalised_adjacency(g), g.x, PROXY_DEPTH)[-1].double()
    rank = metrics.effective_rank(h)
    rank_change, cka = [], []
    for seed in range(PERMUTATIONS):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        rank_change.append(abs(metrics.effective_rank(h[perm]) - rank))
        cka.append(metrics.linear_cka(h, h[perm]))
    show("tab:design -- permuting node identity on ogbn-arxiv, depth-8 propagated features",
         ["measure", "unpermuted", "permuted, largest of the permutations", "reading"],
         [["effective rank", f"{rank:.3f}", f"change {max(rank_change):.1e}",
           "moves by 0"],
          ["linear CKA", "1", f"{max(cka):.1e}", "falls from 1 to below 0.0001"]],
         [f"{PERMUTATIONS} random permutations of the {n} nodes; float64."])


#: The graphs whose adjusted homophily the thesis quotes.
HOMOPHILY_GRAPHS = ("tolokers", "flickr")


def table_homophily() -> None:
    """Edge and adjusted homophily (Platonov et al. 2023) from each graph's labels."""
    import datasets as D
    import torch

    rows = []
    for name in HOMOPHILY_GRAPHS:
        edge_index, n, _ = D.load(name)
        y, _ = D.load_task(name, n)
        row, col = edge_index
        edge = (y[row] == y[col]).double().mean().item()
        degree_ = torch.bincount(torch.cat([row, col]), minlength=n).double()
        by_class = torch.zeros(int(y.max()) + 1, dtype=torch.double)
        by_class.index_add_(0, y.long(), degree_)
        chance = ((by_class / (2 * row.numel())) ** 2).sum().item()
        rows.append([name, f"{edge:.3f}", f"{(edge - chance) / (1 - chance):.3f}"])
    show("homophily -- edge and adjusted homophily",
         ["graph", "edge homophily", "adjusted homophily"], rows,
         ["Adjusted homophily subtracts the edge homophily expected from the degree-weighted "
          "class shares and rescales by its complement."])


def table_geometry() -> None:
    import transfer_geometry as tg

    rows = []
    for dataset, proxy_stem, trained_stem in (
            ("ogbn-arxiv", "phase1_arxiv_measured", "arxiv_runtime_measured"),
            ("Reddit", "phase1_reddit_mass", "gnn_reddit_runtime")):
        proxy = {(c["budget_ratio"], c["mix"]): c for c in document(proxy_stem)["configs"]
                 if c["matching"] == "ward" and c["seed"] == 0}
        acc: dict[tuple, list[float]] = defaultdict(list)
        for r in tg.rows(trained_stem):
            if r.get("matching") in ("ward", None):
                acc[(r["budget_ratio"], r["mix"])].append(100 * r["test_deployed"])
        for b in sorted({b for b, _ in proxy if (b, 1.0) in acc}, reverse=True):
            for mix, arm in ((0.0, "pure deletion"), (1.0, "pure contraction")):
                d = proxy[(b, mix)]["depth"]["degree"][1]
                rows.append([dataset, f"{b:.2f}", arm, f"{d['propagation_error']:.4f}",
                             f"{d['cka']:.3f}", f"{st.mean(acc[(b, mix)]):.2f}",
                             f"{len(acc[(b, mix)])}"])
    show("tab:geometry -- geometry measures at depth 2 against trained accuracy",
         ["dataset", "b", "arm", "propagation error", "CKA", "accuracy (%)", "seeds"], rows)


# ── contested interval ──────────────────────────────────────────────────────

FLOOR_LADDER = [0.52, 0.5175, 0.515, 0.5125, 0.51, 0.508, 0.506, 0.505]
#: The flatness the algebraic-distance slack forecast committed to, in points.
JC_SLACK_FLAT = 0.15
#: Pure ER deletion, shared by every pair; the journals in preference order.
ER = (["deletion_res_3090", "crossing_reddit_long_3090", "crossing_reddit_memory_3090",
       "ladder_reddit_memory_res_3090"], {"deletion": "resistance", "mix": 0.0})


def table_crossing() -> None:
    deletion = rows_at(*ER)
    pairs = {"Ward-4": (["crossing_cap4_3090"], {"matching": "ward"}),
             "LV": (["crossing_loukas_3090", "baselines_loukas_3090"], {"matching": "loukas"}),
             "JC": (["crossing_jc_3090", "baselines_jc_3090", "baselines_jc_mix05_3090"],
                    {"matching": "algebraic_jc"})}
    mixture = {k: cells(s, {**w, "deletion": "resistance", "mix": 0.5}) for k, (s, w) in pairs.items()}
    pure = {k: cells(s, {**w, "mix": 1.0}) for k, (s, w) in pairs.items()}
    # The two external pairs are shown at the rungs of their own contested-interval
    # ladder, the local-variation one.
    external = {round(r["budget_ratio"], 4) for r in journal("crossing_loukas_3090")}
    for arm in (mixture, pure):
        for k in ("LV", "JC"):
            arm[k] = {b: v for b, v in arm[k].items() if b in external}
    rows, runs = [], 0
    for b in FLOOR_LADDER:
        er = {r["seed"]: 100 * r["test_deployed"] for r in deletion[b]}
        components = sorted({r["components"] for r in deletion[b]})
        margin, _, _ = paired_t(mixture["Ward-4"][b], er)
        row = [f"{b:.4f}", " / ".join(map(str, components)), f"{mean(er):.2f}",
               f"{mean(mixture['Ward-4'][b]):.2f}", signed(margin)]
        row += [f"{mean(mixture[k][b]):.2f}" if b in mixture[k] else ".." for k in ("LV", "JC")]
        row += [f"{mean(pure[k][b]):.2f}" if b in pure[k] else ".." for k in ("Ward-4", "LV", "JC")]
        rows.append(row)
        runs += len(er) + sum(len(d[b]) for arm in (mixture, pure) for d in arm.values() if b in d)
    show("tab:crossing -- mixtures and pure arms near Reddit's minimum reachable memory budget",
         ["b", "deletion components", "deletion (%)", "Ward-4 + ER (%)", "margin (points)",
          "LV + ER (%)", "JC + ER (%)", "Ward-4 (%)", "LV (%)", "JC (%)"], rows,
         [f"{runs} runs, RTX 3090. The margin is the Ward-4 mixture minus pure deletion, "
          f"paired over ten seeds; '..' marks a rung not run for that pair."])


# ── calibration ─────────────────────────────────────────────────────────────

LAYER_TERMS = ("t0", "E", "E_dout", "V_din_dout", "V_dout")
#: Resamples of the calibration grid for the layer price's percentile intervals.
BOOTSTRAP_DRAWS = 2000
#: The local refit uses the grid points within this factor of the dataset's node count.
LOCAL_BAND = 1.7


def table_layer_price() -> None:
    import numpy as np

    from hgc import cost

    cal = document("calibration")
    grid = cal["measurements"]
    y = np.array([m["layer_ms"] for m in grid])
    v = np.array([m["nodes"] for m in grid])
    e = np.array([m["edges"] for m in grid])
    d = np.array([m["dim"] for m in grid])

    def fit(idx: np.ndarray) -> tuple[dict, float, float]:
        f = cost.fit(y[idx], v[idx], e[idx], d[idx], d[idx], terms=LAYER_TERMS)
        return f.model.coef, f.median_ape, f.max_ape

    everything = np.arange(len(y))
    coef, median, worst = fit(everything)
    rng = np.random.default_rng(0)
    resampled = (fit(rng.integers(0, len(y), len(y)))[0] for _ in range(BOOTSTRAP_DRAWS))
    draws = np.array([[c.get(t, 0.0) for t in LAYER_TERMS] for c in resampled])
    low, high = np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)
    nodes = document("mem_uncompressed_arxiv")["nodes"]
    near = np.array([i for i in everything if 1 / LOCAL_BAND <= v[i] / nodes <= LOCAL_BAND])
    local, local_median, local_worst = fit(near)

    rows = []
    for term, label, digits in (("E_dout", "alpha_a (ps per directed edge-channel)", 2),
                                ("V_din_dout", "beta (ps per node d_in d_out)", 3),
                                ("V_dout", "gamma (ps per node-channel)", 1)):
        i = LAYER_TERMS.index(term)
        rows.append([label, f"{1e9 * coef[term]:.{digits}f}",
                     f"[{1e9 * low[i]:.{digits}f}, {1e9 * high[i]:.{digits}f}]",
                     f"{1e9 * local[term]:.{digits}f}"])
    rows.append(["t_0, alpha_i", f"{coef['t0']:g}, {coef['E']:g}", "n.r.",
                 f"{local['t0']:g}, {local['E']:g}"])
    rows.append(["median error, in sample", f"{100 * median:.1f}%", "", f"{100 * local_median:.1f}%"])
    rows.append(["worst error, in sample", f"{100 * worst:.1f}%", "", f"{100 * local_worst:.1f}%"])
    zero = [100 * float(np.mean(draws[:, LAYER_TERMS.index(t)] == 0)) for t in ("t0", "E")]
    show(f"tab:layer-price -- forward-layer prices on the {device(cal)}",
         ["coefficient", "global fit", "95% interval", f"local fit, {len(near)} points"], rows,
         [f"{len(y)} grid points; {BOOTSTRAP_DRAWS} resamples of the grid, percentile "
          f"intervals; t_0 and alpha_i are zero in {zero[0]:.1f}% and {zero[1]:.1f}% of them. "
          f"The local fit keeps the points within {LOCAL_BAND}x of {nodes} nodes."])


def table_step_price() -> None:
    cal = document("runtime_calibration")
    order = [("ogbn-arxiv", "gcn", 2), ("ogbn-arxiv", "gcn", 4), ("ogbn-arxiv", "sage", 2),
             ("ogbn-arxiv", "sage", 4), ("reddit", "gcn", 2)]
    rows = []
    for dataset, arch, depth in order:
        rec = cal["datasets"][f"{dataset} {arch} hidden256 depth{depth}"]
        c = rec["coefficients"]
        floor = rec.get("directly_measured_floor")
        rows.append([f"{NAMES[dataset]} {arch.upper()}, depth {depth}",
                     f"{1e3 * c['per_node']:.3f}", f"{1e6 * c['per_edge']:#.3g}",
                     f"{c['const']:#.3g}", f"{rec['n_points']}",
                     f"{100 * rec['median_ape']:.2f} / {100 * rec['worst_ape']:.2f}%",
                     f"{rec['condition']:.1f}",
                     f"{floor['floor']:.4f}" if floor else "n.r."])
    gpus = ", ".join(g.replace("NVIDIA GeForce ", "") for g in cal["readings_from"])
    show(f"tab:step-price -- training-step prices on the {gpus}",
         ["configuration", "node term (us)", "edge term (ns)", "constant (ms)", "points",
          "median / worst error", "condition number", "runtime b_min"], rows,
         ["Hidden width 256; runtime b_min is measured end to end in one session, "
          "n.r. where no session holds both endpoints."])


def table_memory_model() -> None:
    import calibrate_memory

    from hgc import memory

    rows = []
    readings, blobs = calibrate_memory.load(calibrate_memory.SOURCES)
    gpu = ", ".join(sorted({device(b) for b in blobs.values()}))
    for dataset in ("ogbn-arxiv", "reddit"):
        sub = [r for r in readings if (r["dataset"], r["arch"], r["hidden"], r["depth"])
               == (dataset, "gcn", 256, 2)]
        f = memory.fit([r["y"] for r in sub], [(r["n"], r["m"]) for r in sub])
        rows.append([gpu, NAMES[dataset], f"{1e3 * f.model.per_node:.2f}",
                     f"{1e6 * f.model.per_edge:.1f}", f"{f.model.const:.1f}", f"{f.n_points}",
                     f"{100 * f.median_ape:.3f} / {100 * f.worst_ape:.3f}%"])
    cluster = document("memory_calibration_cluster")
    gpu = ", ".join(g.replace("NVIDIA GeForce ", "") for g in cluster["readings_from"])
    for dataset in ("ogbn-arxiv", "reddit"):
        rec = cluster["datasets"][f"{dataset} gcn hidden256 depth2"]
        c = rec["coefficients"]
        rows.append([gpu, NAMES[dataset], f"{1e3 * c['per_node_mb']:.2f}",
                     f"{1e6 * c['per_edge_mb']:.1f}", f"{c['const_mb']:.1f}", f"{rec['n_points']}",
                     f"{100 * rec['median_ape']:.3f} / {100 * rec['worst_ape']:.3f}%"])
    show("tab:memory-model -- peak-memory coefficients for the depth-2 GCN at width 256",
         ["platform", "dataset", "psi_V (kB per node)", "psi_E (MB per 10^6 edges)",
          "psi_0 (MB)", "readings", "median / worst error"], rows,
         ["In-sample errors. The first platform is refitted from its readings; the second "
          "is its recorded calibration."])


# ── forecasts ───────────────────────────────────────────────────────────────


def table_forecasts() -> None:
    import comparison_table
    import operator_slack
    import two_branch_fit as tbf

    rows = []

    # Ceiling steering at the shipped cap, the 500-epoch runs the forecasts were recorded for.
    def gains(steered: str, plain: str, where) -> dict[tuple, float]:
        out = {}
        for b, m in sorted({(r["budget_ratio"], r["mix"]) for r in document(steered)["rows"]},
                           reverse=True):
            s = [r for r in document(steered)["rows"] if (r["budget_ratio"], r["mix"]) == (b, m)]
            p = [r for r in document(plain)["rows"] if (r["budget_ratio"], r["mix"]) == (b, m)
                 and where(r)]
            out[(b, m)] = (100 * (st.mean(r["test_deployed"] for r in s)
                                  - st.mean(r["test_deployed"] for r in p)), s)
        return out

    reddit = gains("gnn_reddit_purity", "gnn_reddit_runtime", lambda r: r["matching"] == "ward")
    values = [g for g, _ in reddit.values()]
    rows.append(["Reddit, ceiling steering at the shipped cap", f"{len(values)} cells",
                 f"gains {signed(min(values))} to {signed(max(values))}; the RMSE of the "
                 f"refitted slack is not in the run records"])
    arxiv = gains("gnn_arxiv_purity", "gnn_arxiv_headline",
                  lambda r: r["matching"] == "ward" and r["arch"] == "gcn" and r["depth"] == 2)
    slack = [100 * st.mean(r["ceiling_test"] - r["test_deployed"] for r in s)
             for _, s in arxiv.values()]
    rows.append(["ogbn-arxiv, ceiling steering at the shipped cap",
                 f"{min(slack):.0f} to {max(slack):.0f} points of slack",
                 "; ".join(f"{signed(g)} at {b:.2f} (mu {m:g})" for (b, m), (g, _) in arxiv.items())])

    # Pure contraction at caps 64 and 4 from the shipped cap's slack.
    pure = lambda r: r["mix"] == 1.0  # noqa: E731
    shipped = tbf.load_cells("ladder_reddit_memory_3090", pure, "ceiling_train", edgeless="reddit")
    s = st.mean(c["ceiling"] - c["acc"] for c in shipped)
    errors = [abs(c["ceiling"] - s - c["acc"])
              for stem in ("cap64_reddit_memory_3090", "cap4_reddit_memory_3090")
              for c in tbf.load_cells(stem, pure, "ceiling_train", edgeless="reddit")]
    rows.append(["Reddit, pure contraction at caps 64 and 4", f"A = C_tr - {100 * s:.2f}",
                 f"worst error {100 * max(errors):.2f}, mean {100 * st.mean(errors):.2f}, "
                 f"{len(errors)} cells"])

    # The Ward crossing at cap 4 against the shipped cap.
    mix = {"matching": "ward", "deletion": "resistance", "mix": 0.5}
    cap4 = comparison_table.arm_scores(["crossing_cap4_3090"], mix, FLOOR_LADDER)[0]
    ship = comparison_table.arm_scores(["crossing_reddit_memory_3090", "crossing_reddit_long_3090"],
                                       mix, FLOOR_LADDER)[0]
    er = cells(*ER)

    def bracket(m: dict) -> str:
        sign = [(b, mean(m[b]) - mean(er[b])) for b in FLOOR_LADDER if b in m]
        for (b1, d1), (b2, d2) in zip(sign, sign[1:]):
            if d1 < 0 <= d2:
                return f"({b2:.4f}, {b1:.4f})"
        return "none"

    rise = [mean(cap4[b]) - mean(ship[b]) for b in FLOOR_LADDER if b in cap4 and b in ship]
    rows.append(["Reddit, Ward crossing at cap 4", "moves looser",
                 f"crossing in {bracket(cap4)} against {bracket(ship)} at the shipped cap; "
                 f"deletion is the same arm; mixture {signed(st.mean(rise), 1)}"])

    # ogbn-arxiv at mu = 1 on local variation.
    arms = {name: (fam, comparison_table.arm_scores(stems, where, [0.80, 0.76], "runtime")[0])
            for name, fam, _, stems, where, _ in comparison_table.ARXIV_ARMS}
    lv1, lv05 = arms["Loukas"][1], arms["Loukas+ER"][1]
    gaps = []
    for b in (0.80, 0.76):
        con = min(mean(d[b]) for fam, d in arms.values() if fam == "contraction")
        dele = max(mean(d[b]) for fam, d in arms.values() if fam == "deletion")
        gaps.append(f"{con - dele:.1f} at {b:.2f}")
    held = all(mean(lv1[b]) >= mean(lv05[b]) for b in (0.80, 0.76))
    rows.append(["ogbn-arxiv, mu = 1 on local variation",
                 "pure contraction at least its even mixture; contraction above deletion",
                 f"LV at mu = 1 at least mu = 0.5 at 0.80 and 0.76: {'yes' if held else 'no'}; "
                 f"worst contraction minus best deletion {', '.join(gaps)}"])

    # Algebraic-distance slack near the minimum reachable budget, forecast to
    # lie within the interval the other two measured operators span over the
    # same near-floor rungs.
    def slack(stems: list[str], where: dict, budgets) -> list[float]:
        found = operator_slack.cells(stems, where)
        return [100 * st.mean(r["ceiling_train"] - r["test_deployed"] for r in found[b])
                for b in budgets]

    others = [x for label, stems, where in operator_slack.ARMS if label != "algebraic JC"
              for x in slack(stems, where, FLOOR_LADDER)]
    _, stems, where = next(a for a in operator_slack.ARMS if a[0] == "algebraic JC")
    near = slack(stems, where, (0.52, 0.51, 0.505))
    rows.append(["Reddit, algebraic-distance slack at 0.52, 0.51, 0.505",
                 f"flat to {JC_SLACK_FLAT} points and within "
                 f"[{min(others):.2f}, {max(others):.2f}]",
                 ", ".join(f"{x:.2f}" for x in near) + f"; range {max(near) - min(near):.2f}"])

    # ogbn-arxiv cap 4 against the shipped cap 14111, from the fidelity branch.
    arxiv_cells = tbf.load_cells("arxiv_runtime_measured",
                                 lambda r: r["arch"] == "gcn" and r["depth"] == 2,
                                 "ceiling_test", edgeless="arxiv")
    reddit_cells = tbf.load_cells("baselines_reddit_memory",
                                  lambda r: r.get("deletion") != "resistance",
                                  "ceiling_test", edgeless="reddit")
    both = [arxiv_cells, reddit_cells]
    theta = tbf.fit(both, "log", True).x
    per_halving = -100 * tbf.slice_of(theta, both, 0, "log", True)[2][2] * math.log(0.5)
    narrow = cells(["cap_train_arxiv_4"], {"mix": 1.0})
    wide = cells(["cap_train_arxiv_14111"], {"mix": 1.0})
    edges = {}
    for stem in ("cap_train_arxiv_4", "cap_train_arxiv_14111"):
        for r in journal(stem):
            edges.setdefault((stem, r["budget_ratio"]), []).append(r["n_edges"])
    forecast, quoted, measured = [], [], []
    for b in (0.80, 0.76):
        halvings = math.log2(st.mean(edges[("cap_train_arxiv_4", b)])
                             / st.mean(edges[("cap_train_arxiv_14111", b)]))
        forecast.append(signed(per_halving * halvings))
        quoted.append(signed(round(per_halving, 1) * halvings))
        measured.append(signed(paired_t(narrow[b], wide[b])[0]))
    rows.append(["ogbn-arxiv, cap 4 against 14111 at 0.80 and 0.76",
                 f"{per_halving:.1f} points per halving of edges: {' and '.join(quoted)} "
                 f"({' and '.join(forecast)} unrounded)",
                 f"measured {' and '.join(measured)}"])
    show("tab:forecasts -- forecasts of the two-branch account on Reddit and ogbn-arxiv",
         ["test", "forecast", "observed"], rows,
         ["Accuracy values in points. The log-retention fidelity branch is the selected form; "
          "the cap forecast is quoted at the coefficient as printed, to one decimal."])


# ── committed rules of the added graphs ─────────────────────────────────────


def table_predictions() -> None:
    import score_predictions as sp

    word = {True: "held", False: "missed", None: "not scored"}
    near = f"q <= {sp.NEAR_FLOOR_Q:g}"
    rows = []

    # Reddit2.
    v = sp.score_reddit2_edgeless(RESULTS)
    rows.append(["Reddit2", "edgeless accuracy equals Reddit's",
                 f"{word[v['pass']]} ({signed(v['diff'])} against at most {v['max_diff']:.2f}, "
                 f"Welch t {v['t']:+.2f} against {v['t_crit']})"])
    v = sp.score_reddit2_memory_floor(RESULTS)
    rows.append(["", f"minimum reachable memory budget {v['predicted_floor']:.4f}; both endpoint "
                 f"peaks within {100 * v['peak_tolerance']:.1f}% of Reddit's fit",
                 f"{word[v['pass']]} ({v['floor']:.4f})"])
    v = sp.score_reddit2_anchor(RESULTS)
    lo, hi = v["range"]
    rows.append(["", f"uncompressed accuracy in [{lo:.2f}, {hi:.2f}] and below Reddit's",
                 f"{word[v['pass']]} ({v['mean']:.2f})"])
    ladder = sp.score_reddit2_ladder(RESULTS)
    misses = [r for r in ladder["fidelity_limited"] if not r["pass"]]
    rows.append(["", f"the ceiling binds nowhere: every pure-contraction cell over "
                 f"{sp.FIDELITY_MARGIN:g} below its bound",
                 f"{word[ladder['fidelity_limited_pass']]}, {len(misses)} cell(s): "
                 + ", ".join(sorted({r['arm'] for r in misses}))])
    rows.append(["", "deletion's loss follows the absolute number of edges kept",
                 word[sp.score_reddit2_absolute_edges(RESULTS)["pass"]]])
    (q_mid, lead_mid), (q_near, lead_near) = sp.REDDIT2_JC_LEAD.items()
    rows.append(["", f"algebraic distance never significantly below deletion, ahead by over "
                 f"{lead_mid:g} at q = {q_mid:g} and over {lead_near:g} at q <= {q_near:g}",
                 word[ladder["jc_beats_er_pass"]]])
    rows.append(["", f"mu = 1: the mixture never significantly above pure contraction; deletion "
                 f"below contraction at {near}", word[ladder["contraction_corner_pass"]]])

    # Flickr.
    fl, rule = sp.score_flickr_ladder(RESULTS), sp.FLICKR_RULES
    (lo, hi), (worth_lo, worth_hi) = rule["anchor_range"], rule["worth_range"]
    rows += [["Flickr", f"anchor in [{lo:g}, {hi:g}] (bootstrap check)",
              f"{word[fl['anchor_in_range']]} ({fl['anchor']:.2f})"],
             ["", f"worth from {worth_lo:g} to {worth_hi:g} points (bootstrap check)",
              f"{word[fl['worth_in_range']]} ({signed(fl['worth'])})"],
             ["", f"JC never significantly below ER; at {near}, ahead by at least half the "
              "graph's worth", word[fl["jc_beats_er_pass"]]],
             ["", f"at the tightest rung, q = 0.01, each deletion arm within "
              f"{rule['reach_edgeless']:.1f} point of the edgeless graph",
              word[fl["deletion_reaches_edgeless_pass"]]],
             ["", "mu = 1: the even mixture never significantly above pure JC",
              word[fl["mixture_not_above_jc_pass"]]],
             ["", f"at {near}, every deletion arm below every contraction arm in mean accuracy",
              word[fl["deletion_below_contraction_pass"]]],
             ["", f"Ward-4 never significantly above random matching from "
              f"q = {rule['ward_from_q']:g} down", word[fl["ward_not_above_control_pass"]]],
             ["", f"raw runtime within {rule['runtime_worst']:.1f} budget points of target and "
              f"arms within {rule['runtime_spread']:.1f} of each other",
              word[fl["runtime_on_target_pass"]]]]

    # The ten small graphs, counted over the graphs each rule applies to.
    graphs = sp.score_small_graphs(RESULTS)
    ladders = sp.score_small_ladders(RESULTS)
    rule = sp.SMALL_RULES

    def count(values: list) -> str:
        scored = [v for v in values if v is not None]
        return f"{sum(scored)} of {len(scored)}"

    rows += [["Ten small graphs",
              f"anchor within {rule['anchor_within']:g} points of the published GCN",
              count([g["anchor_matches_published"] for g in graphs.values()])],
             ["", f"worth at least half the published gain from the graph (Planetoid: "
              f"{rule['planetoid_worth']:g} points)",
              count([g["edges_help"] for g in graphs.values()])],
             ["", f"every pure-contraction ceiling at least {rule['min_ceiling']:.2f}",
              count([g["ceilings_high"] for g in graphs.values()])],
             ["", "algebraic distance never significantly below deletion",
              count([g["jc_not_below_er"] for g in ladders.values()])],
             ["", f"at the tightest rung, q = 0.01, algebraic distance ahead by half the worth "
              f"or more (worth >= {rule['margin_min_worth']:g})",
              count([g["jc_margin_near_floor"] for g in ladders.values()])],
             ["", "mu = 1: the mixture never significantly above pure contraction",
              count([g["mixture_not_above_jc"] for g in ladders.values()])]]

    # tolokers, ROC-AUC.
    anchor, edgeless = sp.score_tolokers_anchor(RESULTS), sp.score_tolokers_edgeless(RESULTS)
    ceilings = sp.score_tolokers_ceilings(RESULTS)
    tightest = min(g for _, b, g in ceilings["gaps"] if b == ceilings["tightest"])
    lad = sp.score_tolokers_ladder(RESULTS)
    above = sum(r["JC+ER-ER"][1] >= sp.T_CRIT for r in lad["rungs"])
    (lo, hi), (e_lo, e_hi) = anchor["range"], edgeless["range"]
    gap = edgeless["gap"]
    rows += [["tolokers", f"uncompressed ROC-AUC in [{lo:.2f}, {hi:.2f}]",
              f"{word[anchor['pass']]} ({anchor['mean']:.2f})"],
             ["", f"edgeless ROC-AUC in [{e_lo:.2f}, {e_hi:.2f}], at least "
              f"{edgeless['min_gap']:g} below the uncompressed graph",
              f"{word[edgeless['pass']]}, {abs(gap):.2f} {'below' if gap > 0 else 'above'}"],
             ["", f"structural coarseners' ceilings within "
              f"{sp.TOLOKERS_CEILING_RULES['within']:g} points of the random matching's",
              f"{word[ceilings['pass']]}, {signed(tightest)} at the tightest rung"],
             ["", "deletion never significantly below the edgeless graph",
              word[lad["deletion_not_below_edgeless"]]],
             ["", f"deletion never significantly below algebraic distance, and above it at "
              f"{near}", f"ordering {word[lad['er_never_below_jc']]}, above near the floor "
              f"{word[lad['er_above_jc_near_floor']]}"],
             ["", "mu = 0: the mixture never significantly above pure deletion",
              f"{word[lad['mixture_not_above_er']]} at {above} rung(s)"]]
    show("tab:predictions -- committed rules and outcomes for the added graphs",
         ["graph", "committed rule", "outcome"], rows,
         [f"Accuracy in percent, differences in points; significant means paired "
          f"|t| >= {sp.T_CRIT} over ten seeds."])


TABLES = {
    "tab:floors": table_floors,
    "tab:datasets": table_datasets,
    "tab:binding": table_binding,
    "tab:external-coarsener": table_external_coarsener,
    "tab:cap": table_cap,
    "tab:steering": table_steering,
    "tab:proxy": table_proxy,
    "tab:design": table_design,
    "tab:geometry": table_geometry,
    "tab:crossing": table_crossing,
    "tab:layer-price": table_layer_price,
    "tab:step-price": table_step_price,
    "tab:memory-model": table_memory_model,
    "tab:forecasts": table_forecasts,
    "tab:predictions": table_predictions,
    "design-permutation": table_design_permutation,
    "homophily": table_homophily,
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--table", choices=sorted(TABLES), action="append", default=[],
                   help="thesis table label or report name; repeat for several")
    p.add_argument("--list", action="store_true", help="list the tables this prints")
    args = p.parse_args()
    if args.list or not args.table:
        print("\n".join(sorted(TABLES)))
        return 0
    for label in args.table:
        TABLES[label]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
