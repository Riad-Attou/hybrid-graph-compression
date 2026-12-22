"""Does reweighting break the memory match?

The memory price is affine in ``(n_nodes, n_edges)`` alone. Horvitz-Thompson
reweighting stores an ``|E|`` weight tensor that the unweighted arm does not
carry -- 229 MB on Reddit -- and if that lands in peak training memory then a
reweighted arm is not at the budget it claims, and every memory-budget baseline
number is void.

Answer this BEFORE running the sweep, not after.

    .venv/bin/python scripts/check_reweight_memory.py --device cuda --dataset reddit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hgc import memory as memory_model, models
from hgc.propagate import Graph, normalised_adjacency
from hgc.reduce import compress
from datasets import load, load_task


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--dataset", default="reddit")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--budget", type=float, default=0.56)
    p.add_argument("--calibration", type=Path,
                   default=Path("results/memory_calibration.json"))
    args = p.parse_args()

    device = torch.device(args.device)
    edge_index, n, x_raw = load(args.dataset)
    d = min(args.dim, x_raw.size(1))
    x = x_raw[:, :d].contiguous()
    g = Graph(edge_index, x, n)
    y, masks = load_task(args.dataset, n)
    n_classes = int(y.max()) + 1

    key = f"{args.dataset} gcn hidden{args.hidden} depth{args.depth}"
    cal = json.loads(args.calibration.read_text())
    co = cal["datasets"][key]["coefficients"]
    model = memory_model.MemoryModel(per_node=co["per_node_mb"],
                                     per_edge=co["per_edge_mb"],
                                     const=co["const_mb"])
    price = memory_model.model_memory_fn(model)

    print(f"{key}: budget {args.budget}, floor "
          f"{memory_model.memory_floor(model, n, g.num_edges):.4f}")

    # gnn.py loads the ORIGINAL feature matrix once, outside every sweep loop,
    # and keeps it resident on the accelerator for the run's whole lifetime --
    # it is needed at the end of each arm for the "accelerant" evaluation pass
    # on the uncompressed operator (models.spmm docstring; hgc/memory.py SCOPE
    # note). Every `train_peak_mb` reading the calibration was fit on was
    # therefore taken with this tensor already resident, stacking every
    # measurement on top of that baseline. Measured directly: leaving it out
    # here undercounted peak memory by ~11% at BOTH of ogbn-arxiv's own
    # calibration extremes (m=0 and the full graph) identically -- a constant
    # offset from an omitted tensor, not a compression- or reweight-dependent
    # effect. Holding it resident, as below, brings both back to within a few
    # percent. Omitting this would make every mode look equally, spuriously
    # "wrong" and bury the reweight-specific signal this script exists to
    # measure.
    x_full = x.to(device)

    worst = 0.0
    for reweight in ("none", "inverse_prob", "degree"):
        red = compress(g, budget_ratio=args.budget, mix=0.0, cost_fn=price,
                       generator=torch.Generator().manual_seed(0),
                       deletion="resistance", reweight=reweight,
                       score_device=device)
        predicted = price(red.graph.num_nodes, red.graph.num_edges, d)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        s = normalised_adjacency(red.graph).to(device)
        xx = red.graph.x.to(device)
        net = models.build("gcn", d, args.hidden, n_classes, args.depth, 0.5).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            out = net(s, xx)
            out.square().mean().backward()
            opt.step()
        measured = torch.cuda.max_memory_allocated(device) / 1e6
        del s, xx, net, opt
        torch.cuda.empty_cache()

        drift = abs(measured - predicted) / predicted
        worst = max(worst, drift)
        print(f"  {reweight:>13}: |E|={red.graph.num_edges} "
              f"predicted {predicted:8.1f} MB  measured {measured:8.1f} MB  "
              f"drift {drift:+.2%}")

    if worst > 0.10:
        print(f"\nFAIL: worst drift {worst:.2%} exceeds epsilon = 0.10. "
              "The reweighted arm is not at the budget it reports; do not run "
              "the memory-budget sweep until this is resolved.")
        return 1
    print(f"\nOK: worst drift {worst:.2%}, within epsilon = 0.10.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
