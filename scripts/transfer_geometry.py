"""The transfer and geometry tables of the Results chapter, from the journals.

    python scripts/transfer_geometry.py

Two tables, both read-only over recorded results.

`tab:transfer` -- the ogbn-arxiv family verdict for GCN and GraphSAGE at depths
2 and 4 on each network's own measured step price (`transfer_measured_arxiv_*`,
run on the RTX 4060 Laptop GPU: Ward at cap 4, `tight`, redundancy deletion,
1500/100, ten paired seeds). Each network carries a same-session uncompressed
anchor, and every arm's achieved ratio is its median step over the anchor's,
read raw. No step is normalised to the anchor runs' SM clock
(scripts/clock_audit.py): under the RTX 4060 Laptop GPU's power cap each
graph's clock is set by its own workload, so scaling by it biases graphs
against each other. The earlier layer-priced sweep (`gnn_arxiv_transfer`,
three seeds, 500/50) is not read.

`tab:transfer-reddit` -- the same verdict on Reddit's memory budget: GraphSAGE
at depth 2 (`reddit_sage2_ladder_3090`, RTX 3090, Ward at
cap 4, `tight`, effective-resistance deletion, 1500/100, ten paired seeds) at
the rungs that sit at the same place q above its own memory floor (0.5443) as
the GCN's 0.90 ... 0.51 above 0.5041, beside the GCN's cap-4 ladder on the same
platform.

`tab:geometry` -- which mix six geometry measures rank best against which mix
trains best, at matched budget. The measures are read from the `phase1_*`
proxy files at depth 2 with the degree-isometric lifting; rank ratios are
scored as distances from the original's (|log ratio|), since the objective is
relative. Dirichlet energy is left out: it is measured on each graph's own
edges and is not comparable across graphs. Proxy seed 0 is the trained graph on
ogbn-arxiv in 14 of 15 cells (the last is two edges apart); on Reddit the proxy
and the trained sweep were built in separate sessions and agree to 0.07% in
nodes and 0.41% in edges. The script prints that check rather than assuming it.
"""

from __future__ import annotations

import collections
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarise_baselines import paired_t  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
MIXES = (0.0, 0.5, 1.0)

#: The four networks of the measured-price transfer sweep, in run order.
NETWORKS = [("gcn", 2), ("sage", 2), ("gcn", 4), ("sage", 4)]

#: Reddit, memory budget: GraphSAGE depth 2 and the GCN depth-2 cap-4
#: ladder it is set beside. Where two journals hold a rung, the first wins.
SAGE_REDDIT = "reddit_sage2_ladder_3090"
SAGE_RUNGS, SAGE_FLOOR = (0.9081, 0.8162, 0.7243, 0.6324, 0.5957, 0.5589, 0.5497), 0.5443
GCN_RUNGS, GCN_FLOOR = (0.90, 0.80, 0.70, 0.60, 0.56, 0.52, 0.51), 0.5041
GCN_REDDIT = {
    0.0: [("deletion_res_3090", lambda r: r["deletion"] == "resistance"),
          ("crossing_reddit_long_3090", lambda r: r["deletion"] == "resistance")],
    0.5: [("crossing_cap4_3090", lambda r: True), ("ladder_cap4_res_mix05_3090", lambda r: True)],
    1.0: [("cap4_reddit_memory_3090", lambda r: True)],
}

MEASURES = ["propagation_error", "cka", "gram_distortion", "spectrum_js",
            "effective_rank_ratio", "stable_rank_ratio"]


def rows(stem: str) -> list[dict]:
    """Accuracy-bearing, error-free rows of a journal."""
    out = []
    for line in open(RESULTS / f"{stem}.jsonl"):
        if '"test_deployed"' not in line:
            continue
        r = json.loads(line)
        if not r.get("error"):
            out.append(r)
    return out


def transfer() -> None:
    print("tab:transfer -- ogbn-arxiv, measured step price, Ward cap 4 + redundancy, "
          "ten paired seeds")
    print(f"{'network':10s} {'budget':>6s} {'mu=0':>6s} {'mu=0.5':>7s} {'mu=1':>6s} "
          f"{'1-0':>6s} {'t':>6s} {'1-0.5':>6s} {'t':>5s}   achieved ratio mu=0/0.5/1")
    for arch, depth in NETWORKS:
        rs = rows(f"transfer_measured_arxiv_{arch}{depth}")
        acc: dict[tuple, dict[int, float]] = collections.defaultdict(dict)
        for r in rs:
            acc[(r["budget_ratio"], r["mix"])][r["seed"]] = 100 * r["test_deployed"]
        anchor = [r for r in rs if r["budget_ratio"] == 1.0]
        a_step = statistics.median(r["step_ms"] for r in anchor)
        ratio = {k: statistics.median(r["step_ms"] / a_step for r in rs
                                      if (r["budget_ratio"], r["mix"]) == k) for k in acc}
        truncated = sum(r["best_epoch"] >= r["epochs"] - r["patience"] for r in rs)
        for b in (0.9, 0.85, 0.8):
            m = {x: statistics.mean(acc[(b, x)].values()) for x in MIXES}
            d10, t10, _ = paired_t(acc[(b, 1.0)], acc[(b, 0.0)])
            d15, t15, _ = paired_t(acc[(b, 1.0)], acc[(b, 0.5)])
            print(f"{arch + ' d' + str(depth):10s} {b:6.2f} {m[0.0]:6.2f} {m[0.5]:7.2f} "
                  f"{m[1.0]:6.2f} {d10:+6.2f} {t10:6.1f} {d15:+6.2f} {t15:5.1f}   "
                  + "/".join(f"{ratio[(b, x)]:.3f}" for x in MIXES))
        print(f"{'':10s} uncompressed {statistics.mean(acc[(1.0, 0.0)].values()):.2f} "
              f"+- {statistics.stdev(acc[(1.0, 0.0)].values()):.2f}, anchor step "
              f"{a_step:.1f} ms, {truncated} of {len(rs)} runs at the cap")
    print()


def _ladder(sources, mix, rungs) -> dict[float, list[dict]]:
    """Rows per rung at one mix, the first journal that holds a rung winning."""
    out: dict[float, list[dict]] = {}
    for stem, where in sources:
        by = collections.defaultdict(list)
        for r in rows(stem):
            b = round(r["budget_ratio"], 4)
            if b in rungs and r["mix"] == mix and where(r):
                by[b].append(r)
        for b, rs in by.items():
            out.setdefault(b, rs)
    return out


def transfer_reddit() -> None:
    print("tab:transfer-reddit -- Reddit memory budget, Ward cap 4 + effective resistance, "
          "ten paired seeds; GraphSAGE depth 2 against the GCN at the same q")
    sage = {m: _ladder([(SAGE_REDDIT, lambda r: True)], m, SAGE_RUNGS) for m in MIXES}
    gcn = {m: _ladder(GCN_REDDIT[m], m, GCN_RUNGS) for m in MIXES}
    seeds = lambda rs: {r["seed"]: 100 * r["test_deployed"] for r in rs}  # noqa: E731
    anchor = rows("reddit_sage2_anchor_3090")
    peak = statistics.mean(r["train_peak_mb"] for r in anchor)
    ladder = [r for m in MIXES for rs in sage[m].values() for r in rs]
    implied = [r["train_peak_mb"] / r["achieved_ratio"] for r in ladder]
    print(f"{'q':>6s} {'budget':>6s} {'mu=0':>6s} {'mu=0.5':>7s} {'mu=1':>6s} {'0.5-0':>6s} {'t':>6s} "
          f"{'1-0':>6s} {'t':>6s} | GCN {'0.5-0':>6s} {'1-0':>6s} | components mu=0/0.5/1")
    worst = 0.0
    for sb, gb in zip(SAGE_RUNGS, GCN_RUNGS):
        q = (sb - SAGE_FLOOR) / (1 - SAGE_FLOOR)
        acc = {m: seeds(sage[m][sb]) for m in MIXES}
        g = {m: statistics.mean(seeds(gcn[m][gb]).values()) for m in MIXES}
        m_ = {m: statistics.mean(acc[m].values()) for m in MIXES}
        d5, t5, _ = paired_t(acc[0.5], acc[0.0])
        d1, t1, _ = paired_t(acc[1.0], acc[0.0])
        g5, g1 = g[0.5] - g[0.0], g[1.0] - g[0.0]
        worst = max(worst, abs(d5 - g5), abs(d1 - g1))
        comps = "/".join(f"{statistics.mean(r['components'] for r in sage[m][sb]):.0f}" for m in MIXES)
        print(f"{q:6.3f} {sb:6.4f} {m_[0.0]:6.2f} {m_[0.5]:7.2f} {m_[1.0]:6.2f} {d5:+6.2f} {t5:6.1f} "
              f"{d1:+6.2f} {t1:6.1f} | {g5:+10.2f} {g1:+6.2f} | {comps}")
    edgeless = statistics.mean(100 * r["test_deployed"] for r in rows("reddit_sage2_edgeless_3090"))
    print(f"GraphSAGE uncompressed {statistics.mean(100 * r['test_deployed'] for r in anchor):.2f}, "
          f"edgeless {edgeless:.2f}; {len(ladder)} ladder runs, best epoch at most "
          f"{max(r['best_epoch'] for r in ladder)}; implied uncompressed peak spreads "
          f"{100 * (max(implied) - min(implied)) / statistics.mean(implied):.3f}% against an anchor "
          f"peak of {peak:.1f} MB; differences agree with the GCN's within {worst:.2f} points")
    print()


def score(entry: dict, name: str) -> float:
    """Lower is better: distances from the original, or 1 - CKA in effect."""
    v = entry[name]
    if name.endswith("rank_ratio"):
        return abs(math.log(v))
    return -v if name == "cka" else v


def geometry() -> None:
    print("tab:geometry -- the mix each measure ranks best against the mix that trains best")
    for dataset, proxy_stem, trained_stem in [
            ("ogbn-arxiv", "phase1_arxiv_measured", "arxiv_runtime_measured"),
            ("Reddit", "phase1_reddit_mass", "gnn_reddit_runtime")]:
        configs = json.load(open(RESULTS / f"{proxy_stem}.json"))["configs"]
        proxy = {(c["budget_ratio"], c["mix"]): c for c in configs
                 if c["matching"] == "ward" and c["seed"] == 0 and c["mix"] in MIXES}
        acc, graph = collections.defaultdict(list), {}
        for r in rows(trained_stem):
            if r.get("matching") in ("ward", None) and r["mix"] in MIXES:
                acc[(r["budget_ratio"], r["mix"])].append(100 * r["test_deployed"])
                graph[(r["budget_ratio"], r["mix"])] = (r["n_nodes"], r["n_edges"])
        worst = max(max(abs(proxy[k]["n_nodes"] - v[0]) / v[0], abs(proxy[k]["n_edges"] - v[1]) / v[1])
                    for k, v in graph.items() if k in proxy)
        print(f"{dataset}: proxy graphs within {100 * worst:.3f}% of the trained ones")
        for b in sorted({b for b, _ in proxy if (b, 1.0) in acc}, reverse=True):
            means = [statistics.mean(acc[(b, m)]) for m in MIXES]
            picks = collections.Counter()
            for name in MEASURES:
                s = [score(proxy[(b, m)]["depth"]["degree"][1], name) for m in MIXES]
                picks[MIXES[s.index(min(s))]] += 1
            d0, d1 = proxy[(b, 0.0)]["depth"]["degree"][1], proxy[(b, 1.0)]["depth"]["degree"][1]
            print(f"  {b:4.2f}: prop.err {d0['propagation_error']:.3f}/{d1['propagation_error']:.3f}"
                  f"  CKA {d0['cka']:.3f}/{d1['cka']:.3f}  acc {means[0]:.2f}/{means[2]:.2f}"
                  f"  measures {dict(sorted(picks.items()))}  network mu={MIXES[means.index(max(means))]}")
    print()


def main() -> int:
    transfer()
    transfer_reddit()
    geometry()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
