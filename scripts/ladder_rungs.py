"""The ladder's budget rule, in one place, so every script computes it alike.

The rungs of a dataset's ladder are fixed relative to its own floor on the
budgeted resource and machine it runs on: ``b = floor + (1 - floor) * q`` for
``q`` in ``QS``, rounded to four decimals, or six once the floor passes 0.99,
where four would merge the near-floor rungs. On Reddit's memory floor the rule
gives back the main ladder the thesis tables use to within a budget point.

    .venv/bin/python scripts/ladder_rungs.py --floor 0.136027
    .venv/bin/python scripts/ladder_rungs.py --analytic cora
    .venv/bin/python scripts/ladder_rungs.py --memory-calibration results/memory_calibration_reddit2.json \\
        --key "reddit2 gcn hidden256 depth2" --nodes 232965 --edges 11606919
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

QS = (0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0.01)


def rungs(floor: float) -> list[float]:
    decimals = 4 if floor <= 0.99 else 6
    return [round(floor + (1 - floor) * q, decimals) for q in QS]


def memory_floor(calibration: Path, key: str, nodes: int, edges: int) -> float:
    """Fraction of peak memory that survives deleting every edge, from a fit."""
    c = json.loads(Path(calibration).read_text())["datasets"][key]["coefficients"]
    edgeless = c["per_node_mb"] * nodes + c["const_mb"]
    return edgeless / (edgeless + c["per_edge_mb"] * edges)


def analytic_floor(name: str, hidden: int = 256, depth: int = 2) -> float:
    """Fraction of a GCN training step's FLOPs that survives deleting every
    edge, at the width, class count and graph `gnn.py` would use."""
    from datasets import feature_width, load, load_splits

    from hgc import cost

    edge_index, n, x = load(name)
    y, _ = load_splits(name, n)
    price = cost.analytic_price_fn(d_in=feature_width(name, x.size(1)), hidden=hidden,
                                   n_classes=int(y.max()) + 1, depth=depth)
    return price(n, 0) / price(n, edge_index.size(1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", type=float)
    ap.add_argument("--analytic", metavar="DATASET",
                    help="compute the floor on the analytic budget for this dataset")
    ap.add_argument("--memory-calibration", type=Path)
    ap.add_argument("--key")
    ap.add_argument("--nodes", type=int)
    ap.add_argument("--edges", type=int)
    args = ap.parse_args()
    if args.floor is not None:
        floor = args.floor
    elif args.analytic:
        floor = analytic_floor(args.analytic)
    else:
        floor = memory_floor(args.memory_calibration, args.key, args.nodes, args.edges)
    print(" ".join(str(b) for b in rungs(floor)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
