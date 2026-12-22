"""Where does mixing beat pure contraction?

Phase 1 found pure contraction optimal at every budget on two real graphs. The
cost algebra says why, and says exactly when it should stop being true.

Contraction is preferred when its damage per unit of budget is lower:

    Delta_c / (a_v + a_e (1 + tau))  <  Delta_d / a_e
    <=>  Delta_c / Delta_d  <  a_v/a_e + 1 + tau

with ``a_v = beta d^2 + gamma d`` the cost of one node, ``a_e = 2 alpha d`` the
cost of one stored edge, and ``tau`` the mean common-neighbour count of merged
pairs -- the parallel superedges a merge collapses for free.

``a_v/a_e`` is fixed by the hardware (8.83 at width 128 here), so the threshold
is ``9.83 + tau``. On ogbn-arxiv tau is about 21 and on Reddit about 489, giving
contraction 31x and 499x of headroom. That is the whole explanation for the
monotone result, and it predicts the escape route:

*   drive ``tau -> 0`` with a locally tree-like graph, so merges collapse
    nothing and the threshold falls to its hardware floor of 9.83;
*   drive ``Delta_c`` up with features unaligned to the structure, so every
    merge destroys signal, while deletion -- which never looks at features --
    is unaffected.

This script builds graphs at the two extremes of both knobs, at a size where the
calibrated budget is valid, and runs the mix ladder at matched cost.

    python scripts/regime.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hgc import cost, env, metrics  # noqa: E402
from hgc.graphs import ring_of_cliques, stochastic_block  # noqa: E402
from hgc.propagate import Graph, degrees, normalised_adjacency, propagate  # noqa: E402
from hgc.reduce import _common_neighbours, compress, contraction_schedule  # noqa: E402
from phase1 import budget_model, depth_profile, evaluate  # noqa: E402


def erdos_renyi(n: int, d: int, degree: float, seed: int) -> Graph:
    """One block, so no community structure and essentially no triangles.

    Clustering is ~degree/n, so ``tau`` is effectively zero and a merge
    collapses nothing beyond the edge joining the pair.
    """
    p = degree / (n - 1)
    return stochastic_block(n=n, d=d, n_blocks=1, p_in=p, p_out=0.0, seed=seed)


def smooth_features(g: Graph, k: int, seed: int) -> torch.Tensor:
    """Features aligned to the structure: white noise smoothed by the graph.

    Adjacent nodes end up similar, so the merge damage term is small even when
    there are no triangles to make merging cheap.
    """
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(g.num_nodes, g.dim, generator=gen)
    s = normalised_adjacency(Graph(g.edge_index, x, g.num_nodes))
    for _ in range(k):
        x = torch.sparse.mm(s, x)
    return x / x.std()


def random_features(g: Graph, seed: int) -> torch.Tensor:
    """Features carrying no structural information at all: the worst case for
    contraction and a complete non-event for deletion."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(g.num_nodes, g.dim, generator=gen)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--nodes", type=int, default=170_000)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--degree", type=float, default=30.0)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--budgets", type=float, nargs="+", default=[0.8, 0.6])
    p.add_argument("--mixes", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--calibration", type=Path, default=Path("results/calibration.json"))
    p.add_argument("--out", type=Path, default=Path("results/regime.json"))
    args = p.parse_args()

    device = torch.device(args.device)
    n, d = args.nodes, args.dim
    cal = json.loads(args.calibration.read_text())
    model, meta = budget_model(cal, n, 1.7)
    print(f"budget: {meta['selected']} refitted on {meta['points']} points, "
          f"in-sample {meta['in_sample_medape']:.1%}")
    c = model.coef
    a_v = c["V_din_dout"] * d * d + c["V_dout"] * d
    a_e = 2 * c["E_dout"] * d
    print(f"a_v/a_e = {a_v / a_e:.2f}  ->  contraction wins unless "
          f"Delta_c/Delta_d > {1 + a_v / a_e:.2f} + tau\n")

    print("building graphs", flush=True)
    er = erdos_renyi(n, d, args.degree, seed=0)
    ring = ring_of_cliques(n=n, d=d, clique=int(args.degree) + 1, seed=0)

    conditions = [
        ("tree-like, unaligned", er, random_features(er, 1)),
        ("tree-like, aligned", er, smooth_features(er, 3, 1)),
        ("clustered, unaligned", ring, random_features(ring, 1)),
        ("clustered, aligned", ring, smooth_features(ring, 3, 1)),
    ]

    rows = []
    for label, base, x in conditions:
        g = Graph(base.edge_index, x.contiguous(), base.num_nodes)
        m = g.num_edges
        common, _ = _common_neighbours(g, device=device)
        tau = float(common.mean())
        floor = cost.sparsification_floor(model, n, m, d)
        threshold = 1 + a_v / a_e + tau
        print(f"\n=== {label} ===")
        print(f"|E|={m} degree={2 * m / n:.1f}  tau={tau:.2f}  "
              f"threshold={threshold:.1f}  floor={floor:.3f}")

        s_ref = normalised_adjacency(g).to(device)
        x_dev = g.x.to(device)
        deg_dev = degrees(g).to(device)
        sample = torch.randperm(n, generator=torch.Generator().manual_seed(0))[
            :2048].to(device)
        reference = depth_profile(s_ref, x_dev, args.depth, sample)
        del s_ref
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"{'budget':>7}{'mix':>6}{'merges':>9}{'dels':>10}{'cost':>7}"
              f"{'err':>9}{'cka':>8}{'comp':>9}")
        for budget in args.budgets:
            if budget < floor:
                print(f"{budget:>7.2f}   below the sparsification floor; "
                      "deletion ineligible, skipped")
                continue
            schedule = contraction_schedule(
                g, generator=torch.Generator().manual_seed(1000),
                matching="random", cost_fn=model, score_device=device,
                quotient="mass")
            for mix in args.mixes:
                red = compress(g, budget_ratio=budget, mix=mix, cost_fn=model,
                               generator=torch.Generator().manual_seed(0),
                               matching="random", deletion="redundancy",
                               score_device=device, quotient="mass",
                               schedule=schedule)
                prof, conn = evaluate(reference, red, device, args.depth,
                                      sample, x_dev, deg_dev)
                deep = prof["degree"][-1]
                rows.append({
                    "condition": label, "tau": tau, "threshold": threshold,
                    "floor": floor, "budget_ratio": budget, "mix": mix,
                    "edges": m, "reached": red.reached,
                    "num_contractions": red.num_contractions,
                    "num_deletions": red.num_deletions,
                    "propagation_error": deep["propagation_error"],
                    "cka": deep["cka"],
                    "effective_rank_ratio": deep["effective_rank_ratio"],
                    "connectivity": conn,
                })
                print(f"{budget:>7.2f}{mix:>6.2f}{red.num_contractions:>9}"
                      f"{red.num_deletions:>10}"
                      f"{model(red.graph.num_nodes, red.graph.num_edges, d) / model(n, m, d):>7.3f}"
                      f"{deep['propagation_error']:>9.4f}{deep['cka']:>8.4f}"
                      f"{conn['components']:>9}"
                      + ("" if red.reached else "  UNREACHED"), flush=True)
        del reference, x_dev, deg_dev
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"environment": env.capture(), "nodes": n, "dim": d,
         "a_v_over_a_e": a_v / a_e, "rows": rows}, indent=2))
    print(f"\nwritten to {args.out}")

    print("\n" + "=" * 74)
    print("best mix per condition and budget (propagation error, then CKA)")
    for label, _, _ in conditions:
        for budget in args.budgets:
            sub = [r for r in rows if r["condition"] == label
                   and r["budget_ratio"] == budget and r["reached"]]
            if not sub:
                continue
            be = min(sub, key=lambda r: r["propagation_error"])
            bc = max(sub, key=lambda r: r["cka"])
            flag = "  <-- MIXING WINS" if (0 < be["mix"] < 1 or 0 < bc["mix"] < 1) else ""
            print(f"  {label:>22} @ {budget:.2f}: err best mix={be['mix']}, "
                  f"cka best mix={bc['mix']}, tau={sub[0]['tau']:.2f}{flag}")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
