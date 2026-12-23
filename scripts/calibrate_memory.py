"""Fit the peak-memory model from readings the downstream sweeps already took.

No new measurement is needed. Every ``gnn.py`` run records ``train_peak_mb``
beside its node and edge counts, so the existing journals are a calibration set
of several hundred points spanning both datasets, two depths and two
architectures. This script fits the model in :mod:`hgc.memory` against them,
writes the coefficients with their validity domain.

Fitted per (dataset, architecture, width, depth), not pooled. The residuals of
a pooled fit are visibly structured by architecture -- GCN running +2 to +4%
against SAGE's -4 to -13% -- and within one configuration the node-proportional
terms are collinear, so only their sum is identified. See :mod:`hgc.memory`.

    .venv/bin/python scripts/calibrate_memory.py
    .venv/bin/python scripts/calibrate_memory.py /path/to/other_machine_run.json

ON A SECOND MACHINE this is a bootstrap, and the order matters. ``gnn.py
--budget-on memory`` is fatal without an entry for its
``(dataset, arch, hidden, depth)`` key, and the fit below needs at least three
``train_peak_mb`` readings per key. So: ``calibrate.py`` first, then a
layer-priced ``--budget-on runtime`` sweep carrying at least the uncompressed
anchor, an intermediate deletion rung and the edge-free endpoint for each key --
that is what ``mem_uncompressed_*.json`` and ``mem_floor_arxiv.json`` are --
then this script pointed at those files, then the ladder. Readings from two
machines are refused rather than pooled: a pooled fit describes neither.

EXCLUDED BY DESIGN: every file recorded while the sparse backward pass still
materialised the transposed operator, and ``gnn_reddit.json`` most of all. It
reports 6779 MB at hidden 128 where a run with the symmetric backward reports
2263 MB at hidden 256 on the same graph -- half the width, a third of the
memory. Mixing it in produces nonsense coefficients, including a negative
activation term. Anyone adding a results file here must check it was produced
with the symmetric backward.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hgc import env, memory  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_sources import by_device, refuse_mixed, resolve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Sources recorded with the symmetric sparse backward only. See the module
# docstring for why gnn_reddit.json is absent and must stay absent.
# `gnn_arxiv_headline.json` and `gnn_arxiv_transfer.json` were also recorded
# under the transposing backward and are left out. Unlike the Reddit case the
# consequence is small -- on ogbn-arxiv the transpose moves peak memory by
# 0.06% to 0.21%, because the transient transpose of a 1.16-million-edge
# operator is negligible beside the activations, where on Reddit's 57 million
# it was the difference between 6779 MB and 2263 MB. Leaving them out moves the
# arxiv depth-2 memory floor from 0.9742 to 0.9726. They stay out anyway: a
# source list that cannot be trusted to mean what it says is worse than a
# smaller one.
SOURCES = [
    "gnn_arxiv_purity.json",
    "gnn_reddit_runtime.json",
    "gnn_reddit_purity.json",
    "mem_uncompressed_arxiv.json",
    "mem_floor_arxiv.json",
    "mem_uncompressed_reddit.json",
]


def load(names: list[str]) -> tuple[list[dict], dict[str, dict]]:
    """Readings, and the files they came from keyed by the name given.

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
            if "train_peak_mb" not in row:
                continue
            out.append({
                "dataset": blob["dataset"], "arch": row["arch"],
                "n": row["n_nodes"], "m": row["n_edges"],
                "hidden": blob["hidden"], "depth": row["depth"],
                "y": row["train_peak_mb"], "src": str(name),
            })
    return out, blobs


def build_parser() -> argparse.ArgumentParser:
    """The memory calibration's command-line options."""
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*", default=SOURCES,
                    help="results files to fit from. A bare name is looked up "
                         "under results/; anything with a separator is a path, "
                         "which is how a second machine's readings get in "
                         "without being copied here. Defaults to the RTX 4060 "
                         "Laptop GPU's list")
    ap.add_argument("--out", type=Path, default=RESULTS / "memory_calibration.json")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    rows, blobs = load(args.sources)
    if not rows:
        print("FATAL: no readings found; run a gnn.py sweep first", file=sys.stderr)
        return 1

    grouped = by_device(blobs)
    conflict = refuse_mixed(grouped)
    if conflict:
        print(f"FATAL: {conflict}", file=sys.stderr)
        return 2

    out: dict = {"sources": [str(s) for s in args.sources],
                 # which machine the READINGS were taken on, which is what the
                 # coefficients describe -- not the machine running this fit
                 "readings_from": grouped,
                 "environment": env.capture(),
                 "excluded": {
        "gnn_reddit.json": "recorded under the transposing sparse backward; "
                           "different memory regime"},
        "datasets": {}}

    groups = sorted({(r["dataset"], r["arch"], r["hidden"], r["depth"]) for r in rows})
    for key in groups:
        sub = [r for r in rows if (r["dataset"], r["arch"], r["hidden"], r["depth"]) == key]
        if len(sub) < 3:
            continue
        label = f"{key[0]} {key[1]} hidden{key[2]} depth{key[3]}"
        print(f"\n{label}: {len(sub)} readings")
        fitted = memory.fit([r["y"] for r in sub], [(r["n"], r["m"]) for r in sub])
        print(f"  {fitted.model.summary()}")
        print(f"  in-sample median {100*fitted.median_ape:.3f}%  "
              f"worst {100*fitted.worst_ape:.3f}%")

        ns = [r["n"] for r in sub]
        ms = [r["m"] for r in sub]
        out["datasets"][label] = {
            "dataset": key[0], "arch": key[1], "hidden": key[2], "depth": key[3],
            "coefficients": {"per_node_mb": fitted.model.per_node,
                             "per_edge_mb": fitted.model.per_edge,
                             "const_mb": fitted.model.const},
            "median_ape": fitted.median_ape, "worst_ape": fitted.worst_ape,
            "n_points": fitted.n_points,
            "validity_domain": {
                "n": [min(ns), max(ns)], "m": [min(ms), max(ms)],
                "note": "full-batch training, peak allocated, post-spmm-fix",
            },
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
