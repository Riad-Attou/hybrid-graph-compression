"""Test whether the calibrated cost model transfers to a real graph.

The model was fitted on synthetic stochastic-block graphs. Real graphs have
heavy-tailed degree distributions and a meaningful vertex ordering, and sparse
kernel time is known to depend on both. A coefficient set that silently
absorbed the synthetic degree distribution would not transfer, and the whole
budget would be describing a graph family rather than a machine.

Three comparisons, in order of what they isolate:

1.  real graph, original vertex order  vs  the model's prediction
2.  the same, against a SYNTHETIC graph matched on |V|, |E| and d
       -> isolates the effect of real topology at fixed size
3.  the real graph under random vertex permutations
       -> isolates locality, which no (|V|,|E|,d) model can see

Only the features are synthetic; the structure is the real citation graph.
The cost model does not depend on feature values, only on their width.

    python scripts/validate_real.py --device cuda --dims 64 128 256
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
import zipfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hgc import cost, env, profiling  # noqa: E402
from hgc.graphs import stochastic_block  # noqa: E402
from hgc.propagate import Graph, normalised_adjacency  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import load_arxiv as _load_arxiv  # noqa: E402


def load_arxiv(archive: Path):
    """Shared loader; returns (edge_index, |V|) for this script's signature.

    The edge convention -- undirected, deduplicated, self-loop free, row < col --
    has to be identical everywhere or ``|E|`` means two different things and the
    cost model is calibrated against one of them.
    """
    edge_index, n, _ = _load_arxiv(archive)
    return edge_index, n


ARXIV_URL = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"


def time_layer(g: Graph, device: torch.device, d: int, warmup: int, repeats: int):
    s = normalised_adjacency(g).to(device)
    x = g.x.to(device)
    w = torch.randn(d, d, device=device)

    def layer() -> torch.Tensor:
        return torch.sparse.mm(s, x @ w)

    return profiling.benchmark(layer, device=device, warmup=warmup, repeats=repeats)


def permute(g: Graph, generator: torch.Generator) -> Graph:
    """Relabel vertices. Mathematically identical graph, different locality."""
    perm = torch.randperm(g.num_nodes, generator=generator)
    a, b = perm[g.edge_index[0]], perm[g.edge_index[1]]
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    order = torch.argsort(lo * g.num_nodes + hi)
    return Graph(torch.stack([lo[order], hi[order]]), g.x[torch.argsort(perm)],
                 g.num_nodes)


def build_parser() -> argparse.ArgumentParser:
    """The real-graph validation's command-line options."""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--archive", type=Path, default=Path("data/arxiv.zip"))
    p.add_argument("--calibration", type=Path, default=Path("results/calibration.json"))
    p.add_argument("--dims", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--repeats", type=int, default=60)
    p.add_argument("--permutations", type=int, default=3)
    p.add_argument("--local-band", type=float, default=1.7,
                   help="refit using only calibration points whose |V| is within "
                        "this factor of the target. The model is linear in |V| but "
                        "the machine is not, so a wide span biases the ends")
    p.add_argument("--out", type=Path, default=Path("results/validate_real.json"))
    return p


def main() -> int:
    args = build_parser().parse_args()

    try:
        device = profiling.resolve_device(args.device)
    except profiling.DeviceUnavailable as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2

    cal = json.loads(args.calibration.read_text())
    model = cost.CostModel(cal["fits"][cal["selected"]]["coef"], calibrated=True)
    TERMS = ("t0", "E", "E_dout", "V_din_dout", "V_dout")
    lo_ws, hi_ws = cal["validity_domain"]["working_set_mb"]
    print(f"model {cal['selected']} fitted on synthetic graphs, "
          f"valid for working set {lo_ws:.0f}-{hi_ws:.0f} MB")

    edge_index, n = load_arxiv(args.archive)
    m = int(edge_index.size(1))
    print(f"ogbn-arxiv: |V|={n} |E|={m} (symmetrised, undirected) "
          f"avg degree {2 * m / n:.1f}")

    # Refit on the calibration points near this graph's size. Compression moves
    # |V| by well under one octave, so the budget is only ever used locally;
    # fitting across the full grid asks for extrapolation that is not needed
    # and that the linear-in-|V| form cannot deliver.
    near = [r for r in cal["measurements"]
            if 1 / args.local_band <= r["nodes"] / n <= args.local_band]
    local = None
    if len(near) >= 8:
        f_local = cost.fit([r["layer_ms"] for r in near], [r["nodes"] for r in near],
                           [r["edges"] for r in near], [r["dim"] for r in near],
                           [r["dim"] for r in near], terms=TERMS)
        local = f_local.model
        span = (min(r["nodes"] for r in near), max(r["nodes"] for r in near))
        print(f"local refit: {len(near)} points, |V| {span[0]}-{span[1]}, "
              f"in-sample {f_local.median_ape:.1%}")
    else:
        print(f"local refit skipped: only {len(near)} calibration points near |V|={n}")
    print()

    gen = torch.Generator().manual_seed(0)
    rows = []
    print(f"{'d':>5}{'ws MB':>8}{'measured':>11}{'global':>10}{'err':>8}"
          f"{'local':>10}{'err':>8}{'synthetic':>11}{'perm':>7}")

    for d in args.dims:
        ws = n * d * 4 / 1e6
        x = torch.randn(n, d, generator=gen)
        real = Graph(edge_index, x, n)

        t_real = time_layer(real, device, d, args.warmup, args.repeats)
        pred = model(n, m, d)

        # Synthetic control matched on |V|, |E|, d. The block probabilities do
        # not map linearly to an edge count, so rescale until it actually
        # matches -- an unmatched control compares nothing.
        p_edge = 2 * m / (n * (n - 1))
        syn = stochastic_block(n=n, d=d, n_blocks=8,
                               p_in=p_edge * 2, p_out=p_edge / 4, seed=0)
        for _ in range(4):
            if abs(syn.num_edges - m) / m < 0.02:
                break
            p_edge *= m / max(syn.num_edges, 1)
            syn = stochastic_block(n=n, d=d, n_blocks=8,
                                   p_in=p_edge * 2, p_out=p_edge / 4, seed=0)
        t_syn = time_layer(syn, device, d, args.warmup, args.repeats)

        perms = []
        for i in range(args.permutations):
            pg = permute(real, torch.Generator().manual_seed(100 + i))
            perms.append(time_layer(pg, device, d, args.warmup // 2, args.repeats // 2).median_ms)

        err = (pred - t_real.median_ms) / t_real.median_ms
        pred_l = local(n, m, d) if local else float("nan")
        err_l = (pred_l - t_real.median_ms) / t_real.median_ms if local else float("nan")
        spread = (max(perms) - min(perms)) / t_real.median_ms if perms else 0.0
        print(f"{d:>5}{ws:>8.0f}{t_real.median_ms:>10.3f}{pred:>10.3f}{err:>+8.1%}"
              f"{pred_l:>10.3f}{err_l:>+8.1%}{t_syn.median_ms:>10.3f}"
              f"({syn.num_edges/m:.0%}){spread:>6.1%}")

        rows.append({
            "dim": d, "working_set_mb": ws, "in_domain": lo_ws <= ws <= hi_ws,
            "measured_ms": t_real.median_ms, "predicted_ms": pred,
            "relative_error": err, "cv": t_real.cv,
            "local_predicted_ms": pred_l, "local_error": err_l,
            "synthetic_edge_match": syn.num_edges / m,
            "synthetic_matched_ms": t_syn.median_ms,
            "synthetic_vs_real": (t_syn.median_ms - t_real.median_ms) / t_real.median_ms,
            "permuted_ms": perms, "permutation_spread": spread,
        })

    inside = [r for r in rows if r["in_domain"]]
    worst = max((abs(r.get("local_error", r["relative_error"]))
                 for r in inside), default=float("nan"))
    print()
    if inside and worst <= 0.10:
        print(f"TRANSFERS. Worst in-domain error {worst:.1%}, within the 10% the model\n"
              "was selected at. Coefficients fitted on synthetic graphs describe the\n"
              "real citation graph, so the budget measures the MACHINE, not the graph\n"
              "family. Say so explicitly in the thesis.")
    elif inside:
        print(f"DOES NOT TRANSFER. Worst in-domain error {worst:.1%}.\n"
              "Structure matters beyond (|V|,|E|,d). Compare the synthetic-matched\n"
              "column: if it also misses, the fit is at fault; if it matches while the\n"
              "real graph does not, the difference is topology and the model needs a\n"
              "structural term or a per-dataset calibration. Either way this is a\n"
              "reportable finding, not a failure.")

    struct = [abs(r["synthetic_vs_real"]) for r in rows]
    if struct:
        print(f"\nsynthetic vs real at matched |V|,|E|,d: up to {max(struct):.1%} apart")
    perm_spread = [r["permutation_spread"] for r in rows]
    if perm_spread:
        print(f"vertex ordering alone moves runtime by up to {max(perm_spread):.1%} "
              "at fixed graph")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"environment": env.capture(), "dataset": "ogbn-arxiv",
         "nodes": n, "edges": m, "calibration": cal["selected"], "rows": rows},
        indent=2))
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
