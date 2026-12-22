"""Phase 1: the propagation--diversity tension on ogbn-arxiv, at matched cost.

The thesis skeleton lists four findings obtained from an interactive
linear-propagation sandbox on synthetic graphs. They are hypotheses. This
script is what turns them into results or kills them:

1.  the per-depth error curves of deletion and contraction CROSS, so a
    one-step criterion picks the wrong family for a deeper model;
2.  candidate geometry measures disagree by roughly an order of magnitude on
    identical compressions;
3.  redundancy-weighted sampling beats a matched-cost random control;
4.  rank inflation through disconnection is reproducible, which is what rules
    out any absolute-rank objective.

Everything is compared at matched COST, never at matched reduction percentage.
The budget is the locally refitted cost model, the achieved cost of every
configuration is checked against its target, and a subset is re-timed on the
machine so that "matched" is a measurement rather than an assumption.

The restriction/lifting pair is ablated rather than fixed, because it turns out
to decide the coarsening result on its own.

    python scripts/phase1.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hgc import cost, env, metrics, profiling, reduce  # noqa: E402
from hgc.propagate import (  # noqa: E402
    Graph, degree_scale, degrees, lift, lift_degree, normalised_adjacency,
    restrict_degree,
)
from hgc.reduce import (  # noqa: E402
    compress, contraction_schedule, default_size_cap,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import DATASETS, load  # noqa: E402

TERMS = ("t0", "E", "E_dout", "V_din_dout", "V_dout")


# ── data ────────────────────────────────────────────────────────────────────


def budget_model(cal: dict, n: int, band: float) -> tuple[cost.CostModel, dict]:
    """Refit the selected model on calibration points near this graph's size.

    The model is linear in ``|V|`` and the machine is not: across the full grid
    the residuals go monotone, and within a narrow band they do not. Compression
    only ever moves ``|V|`` downward by well under an octave, so a local fit is
    what the budget actually needs.
    """
    near = [r for r in cal["measurements"] if 1 / band <= r["nodes"] / n <= band]
    if len(near) < 8:
        raise SystemExit(
            f"only {len(near)} calibration points within {band}x of |V|={n}; "
            "recalibrate around this size before budgeting against it"
        )
    fit = cost.fit(
        [r["layer_ms"] for r in near], [r["nodes"] for r in near],
        [r["edges"] for r in near], [r["dim"] for r in near],
        [r["dim"] for r in near], terms=TERMS,
    )
    span = (min(r["nodes"] for r in near), max(r["nodes"] for r in near))
    return fit.model, {
        "coef": fit.model.coef, "points": len(near), "fitted_span": list(span),
        "in_sample_medape": fit.median_ape, "band": band,
        "global_coef": cal["fits"][cal["selected"]]["coef"],
        "selected": cal["selected"],
    }


# ── measurement ─────────────────────────────────────────────────────────────


def depth_profile(s: torch.Tensor, x: torch.Tensor, k: int,
                  sample: torch.Tensor) -> list[dict]:
    """Geometry of ``S^j X`` for ``j = 1..k``, on one graph, in one node space.

    Four geometry measures are recorded rather than one. The thesis has to
    choose which enters the objective, and the screening claim is that they
    disagree by an order of magnitude on identical compressions -- which can
    only be checked by carrying all of them through the same runs.
    """
    out, h = [], x
    for _ in range(k):
        h = torch.sparse.mm(s, h)
        sigma = metrics.singular_values(h)
        rows = h.index_select(0, sample)
        out.append({
            # kept in HOST memory. Eight depths of a real graph is a gigabyte of
            # accelerator, and the combinatorial scoring later in each
            # configuration needs several more; one depth is moved back at a
            # time, which costs a copy and buys the headroom.
            "h": h.cpu(),
            "effective_rank": metrics.effective_rank_of(sigma),
            "stable_rank": metrics.stable_rank_of(sigma),
            "spectrum": metrics.normalised_spectrum(sigma),
            # the reference Gram is constant across the sweep; computing it once
            # removes it from the inner loop entirely
            "gram": rows @ rows.T,
        })
    return out


def evaluate(reference: list[dict], red, device: torch.device, k: int,
             sample: torch.Tensor, x_dev: torch.Tensor,
             deg_orig: torch.Tensor) -> tuple[dict[str, list[dict]], dict]:
    """Compare a compressed graph against the reference, in the ORIGINAL space.

    Every quantity is read after lifting. A coarsened representation is never
    compared directly against the original: it has the wrong number of rows,
    and any measure that tolerates that is measuring the wrong thing.

    Both restriction/lifting conventions are carried through the same
    compression, because the choice turns out to dominate every number here.
    They coincide exactly when nothing was merged, so the pure-deletion arm is
    identical under both and the ablation isolates coarsening alone.
    """
    s_hat = normalised_adjacency(red.graph).to(device)
    assignment = red.assignment.to(device)
    n_c = red.graph.num_nodes
    scale = degree_scale(assignment, deg_orig, n_c)

    deg_c = _degrees(red.graph).to(device)
    edge_index = red.graph.edge_index.to(device)

    starts = {
        # R averages members; P broadcasts. The convention already in the code.
        "mean": (red.graph.x.to(device), lambda h: lift(h, assignment)),
        # R = P^T with P an isometry respecting sqrt(deg).
        "degree": (restrict_degree(x_dev, assignment, scale, n_c),
                   lambda h: lift_degree(h, assignment, scale)),
    }

    out: dict[str, list[dict]] = {}
    for name, (h0, lifter) in starts.items():
        rows, h_hat = [], h0
        for j in range(k):
            h_hat = torch.sparse.mm(s_hat, h_hat)
            lifted = lifter(h_hat)
            ref = reference[j]
            ref_h = ref["h"].to(device, non_blocking=True)

            sigma = metrics.singular_values(lifted)
            erank = metrics.effective_rank_of(sigma)
            srank = metrics.stable_rank_of(sigma)
            rows.append({
                "depth": j + 1,
                "propagation_error": metrics.relative_error(ref_h, lifted),
                "effective_rank": erank,
                "effective_rank_ratio": erank / ref["effective_rank"],
                "stable_rank": srank,
                "stable_rank_ratio": srank / ref["stable_rank"],
                "spectrum_js": metrics.js_divergence(
                    ref["spectrum"], metrics.normalised_spectrum(sigma)),
                "gram_distortion": _gram(ref["gram"],
                                         lifted.index_select(0, sample)),
                "cka": metrics.linear_cka(ref_h, lifted),
                # Dirichlet energy is read on each graph's OWN edges, so the
                # coarse value is not strictly like-for-like. A diagnostic.
                "dirichlet_energy": metrics.dirichlet_energy(
                    edge_index, deg_c, h_hat),
            })
            del ref_h
        out[name] = rows

    sizes = torch.bincount(red.assignment)
    conn = metrics.connectivity(red.graph.edge_index, red.graph.num_nodes)
    conn["max_cluster"] = int(sizes.max())
    conn["merged_clusters"] = int((sizes > 1).sum())
    return out, conn


def _gram(reference_gram: torch.Tensor, rows: torch.Tensor) -> float:
    """Gram distortion against a precomputed reference Gram.

    The node sample is FIXED across the whole sweep, so configurations are
    paired rather than each carrying its own sampling noise.
    """
    gb = rows @ rows.T
    return float(torch.linalg.matrix_norm(gb - reference_gram)
                 / (torch.linalg.matrix_norm(reference_gram) + 1e-12))


def _degrees(g: Graph) -> torch.Tensor:
    """Degrees including the self-loop, matching ``normalised_adjacency``."""
    w = (torch.ones(g.num_edges, dtype=g.x.dtype) if g.edge_weight is None
         else g.edge_weight)
    deg = torch.ones(g.num_nodes, dtype=g.x.dtype)
    if g.num_edges:
        deg.index_add_(0, g.edge_index[0], w).index_add_(0, g.edge_index[1], w)
    return deg


def time_layer(g: Graph, device: torch.device, d: int, warmup: int, repeats: int):
    s = normalised_adjacency(g).to(device)
    x = g.x.to(device)
    w = torch.randn(d, d, device=device)

    def layer() -> torch.Tensor:
        return torch.sparse.mm(s, x @ w)

    timing = profiling.benchmark(layer, device=device, warmup=warmup, repeats=repeats)
    mem = profiling.peak_memory(layer, device=device)
    return timing, mem


# ── the sweep ───────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """The proxy study's command-line options."""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dataset", default="ogbn-arxiv", choices=sorted(DATASETS))
    p.add_argument("--archive", type=Path, default=None)
    p.add_argument("--graph-device", default=None,
                   help="device holding the graph itself. On a large edge list "
                        "the coarsening algebra dominates, and it is a sort; "
                        "keep it on the accelerator")
    p.add_argument("--calibration", type=Path, default=Path("results/calibration.json"))
    p.add_argument("--runtime-price", default="layer", choices=("layer", "measured"),
                   help="which price defines 'matched cost'. 'layer' is the "
                        "forward-only microbenchmark the earliest results "
                        "used, kept as the default so those stay "
                        "reproducible. 'measured' uses the training-step "
                        "model from scripts/calibrate_runtime.py, which is the "
                        "axis the downstream study is matched on; under 'layer' "
                        "this study's mix grid spans 0.747 to 0.571 in achieved "
                        "step time at a nominal budget of 0.50")
    p.add_argument("--runtime-calibration", type=Path,
                   default=Path("results/runtime_calibration.json"),
                   help="coefficients from scripts/calibrate_runtime.py")
    p.add_argument("--price-config", default="gcn hidden256 depth2",
                   help="which measured training step prices this proxy. This "
                        "module trains nothing, so a measured budget has to be "
                        "borrowed from the downstream workload it stands in "
                        "for; naming it is part of the result")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--budgets", type=float, nargs="+",
                   default=[0.9, 0.8, 0.7, 0.6, 0.5])
    p.add_argument("--mixes", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--quotient", default="unit", choices=("unit", "mass"),
                   help="'unit' discards intra-cluster mass and inserts a unit "
                        "self-loop (the original operation); 'mass' retains it as "
                        "a weighted self-loop, making the coarse operator the "
                        "exact Galerkin projection P^T S P")
    p.add_argument("--size-cap", type=int, default=None,
                   help="max cluster size; default 4 -- see "
                        "hgc.reduce.default_size_cap. The cap binds at "
                        "tight budgets and confounds them, so it is reported "
                        "and sweepable rather than hidden")
    p.add_argument("--ward-dim", type=int, default=256,
                   help="random-projection width for the stacked multi-depth "
                        "signal used by the 'ward' matching. Johnson-"
                        "Lindenstrauss preserves the pairwise squared distances "
                        "the Ward increment is built from")
    p.add_argument("--ward-weights", default="tight", choices=reduce.WARD_WEIGHTS,
                   help="depth-weight scheme for the multi-depth certificate. "
                        "'tight' uses the sharpened bound; 'loose' reproduces "
                        "the earliest recorded runs, which minimised a valid "
                        "but looser bound")
    p.add_argument("--matchings", nargs="+", default=["feature", "cost", "random"],
                   help="contraction matching strategies to compare. Deletion is "
                        "held at 'redundancy' throughout so the comparison "
                        "isolates matching; run 1 already established that "
                        "redundancy sampling beats random deletion at every budget")
    p.add_argument("--local-band", type=float, default=1.7)
    p.add_argument("--gram-sample", type=int, default=2048)
    p.add_argument("--timing-seed", type=int, default=0,
                   help="which seed's configurations get re-timed on the machine")
    p.add_argument("--no-timing", action="store_true")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--out", type=Path, default=None)
    return p


def main() -> int:
    p = build_parser()
    args = p.parse_args()
    if args.out is None:
        args.out = Path(f"results/phase1_{args.dataset.replace('-', '_')}.json")

    try:
        device = profiling.resolve_device(args.device)
    except profiling.DeviceUnavailable as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2

    edge_index, n, x_full = load(args.dataset, args.archive)
    m = int(edge_index.size(1))
    d = min(args.dim, x_full.size(1))
    gdev = torch.device(args.graph_device) if args.graph_device else torch.device("cpu")
    x = x_full[:, :d].contiguous().to(gdev)
    g = Graph(edge_index.to(gdev), x, n)
    g.validate()
    truncated = "" if d == x_full.size(1) else f" (first {d} of {x_full.size(1)})"
    print(f"{args.dataset} |V|={n} |E|={m} avg degree {2 * m / n:.1f}, "
          f"d={d}{truncated}, graph on {gdev}")

    if args.runtime_price == "measured":
        # The forward-layer price below misprices node removal against edge
        # removal -- 9.23 against a measured 19.7 on ogbn-arxiv -- so a ladder
        # matched on it hands the contraction arm progressively less real
        # compute as the budget tightens: at nominal 0.50 the mix grid spans
        # 0.747 down to 0.571 in achieved training-step time. That is a
        # mislabelled axis, and this branch replaces it with the measured one.
        #
        # A MODELLING CHOICE, not a bug fix, and it must be stated. This module
        # is a LINEAR PROPAGATION PROXY: it trains nothing and has no
        # architecture, so it has no training step of its own to be matched on.
        # Pricing it by a measured training step means pricing it by the step of
        # a chosen REFERENCE workload -- `--price-config`, the downstream model
        # this proxy stands in for. That is what makes this study's axis mean
        # the same thing as the downstream study's. The layer price remains the
        # default so existing results stay reproducible.
        key = f"{args.dataset} {args.price_config}"
        rc = json.loads(args.runtime_calibration.read_text())
        if key not in rc["datasets"]:
            raise SystemExit(
                f"no measured runtime price for {key!r}. "
                f"Have: {sorted(rc['datasets'])}. "
                f"Run scripts/calibrate_runtime.py first.")
        entry = rc["datasets"][key]
        co = entry["coefficients"]
        model = cost.step_time_fn(cost.StepTimeModel(**co))
        # `in_fitted_span` reports whether a compressed graph sits inside the
        # range the price was fitted over. The layer price takes that from its
        # local |V| band; the measured one carries its own validity domain, and
        # the column means the same thing either way.
        lo_v, hi_v = entry["validity_domain"]["n"]
        model_meta = {"source": "measured step time", "price_config": key,
                      "from": entry["source"], "median_ape": entry["median_ape"],
                      "coefficients": co, "fitted_span": [lo_v, hi_v]}
        print(f"budget: measured training-step model for {key}, "
              f"from {entry['source']} (median {100 * entry['median_ape']:.2f}%)")
        if entry.get("weakly_identified"):
            print("  WARNING: that fit cannot separate the per-node from the "
                  "per-edge term, which is the split this study's mix grid "
                  "moves along. Treat its budget axis as unidentified.")
    else:
        cal = json.loads(args.calibration.read_text())
        model, model_meta = budget_model(cal, n, args.local_band)
        lo_v, hi_v = model_meta["fitted_span"]
        print(f"budget: {model_meta['selected']} refitted on {model_meta['points']} "
              f"points, |V| {lo_v}-{hi_v}, in-sample {model_meta['in_sample_medape']:.1%}")

    # Under the measured price these are all equal: a training-step model is
    # fitted at one width and does not vary with `w`. That is correct rather
    # than a defect, and the three identical numbers say so plainly.
    floors = {str(w): cost.sparsification_floor(model, n, m, w)
              for w in (64, 128, 256)}
    print("sparsification floor: " + "  ".join(
        f"d={w}: {v:.3f}" for w, v in floors.items()))
    print(f"at d={d} any budget below {floors[str(d)]:.3f} is coarsening-only "
          "by construction\n")

    # reference: computed once, and its geometry is what every ratio is relative to
    s_ref = normalised_adjacency(g).to(device)
    x_dev = x.to(device)
    deg_dev = degrees(g).to(device)
    sample = torch.randperm(n, generator=torch.Generator().manual_seed(0))[
        :min(args.gram_sample, n)].to(device)
    print(f"c0 = {model(n, m, d):.3f} ms at d={d}")
    reference = depth_profile(s_ref, x_dev, args.depth, sample)
    # the reference operator is never needed again, and on a dense graph it is
    # over a gigabyte of accelerator that the scoring pass needs back
    del s_ref
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ref_conn = metrics.connectivity(edge_index, n)
    print("reference effective rank by depth: " + " ".join(
        f"{r['effective_rank']:.1f}" for r in reference))
    print(f"reference connectivity: {ref_conn}\n")

    # Stacked, weighted propagated snapshots for the 'ward' matching. The
    # certified bound on the multi-depth loss is a weighted k-means objective on
    # this embedding, so merging two clusters increases it by exactly the
    # weighted Ward increment. eta_t follows from the bound's telescoping.
    ward_signal = None
    if "ward" in args.matchings:
        norms = [float(torch.linalg.matrix_norm(r["h"])) ** 2 for r in reference]
        eta = reduce.certificate_weights(norms, args.ward_weights)   # lambda_k = 1
        blocks = [x_dev] + [r["h"].to(device) for r in reference]
        stacked = torch.cat([b * (e ** 0.5) for b, e in zip(blocks, eta)], dim=1)
        del blocks
        if args.ward_dim and args.ward_dim < stacked.size(1):
            proj = torch.randn(stacked.size(1), args.ward_dim, device=device,
                               generator=torch.Generator(device=device).manual_seed(0))
            stacked = (stacked @ proj) / (args.ward_dim ** 0.5)
            del proj
        ward_signal = stacked.cpu()
        del stacked
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"ward signal: {tuple(ward_signal.shape)}, "
              f"weights {args.ward_weights}, eta = "
              + " ".join(f"{e:.3g}" for e in eta))

    c0 = model(n, m, d)
    jobs = [(seed, arm, ratio, mix)
            for seed in args.seeds for arm in args.matchings
            for ratio in args.budgets for mix in args.mixes]

    configs = []
    schedules: dict[tuple[int, str], object] = {}
    started = time.time()
    print(f"{'seed':>5}{'arm':>11}{'budget':>8}{'mix':>6}{'merges':>8}{'dels':>9}"
          f"{'|V|':>8}{'|E|':>9}{'cost':>8}{'err':>8}{'e1':>8}{'eK':>8}"
          f"{'eK(mean)':>10}{'erK':>7}{'comp':>7}")

    for seed, arm, ratio, mix in jobs:
        key = (seed, arm)
        if key not in schedules:
            schedules.clear()   # one live schedule at a time; they are large
            schedules[key] = contraction_schedule(
                g, generator=torch.Generator().manual_seed(1000 + seed),
                matching=arm, cost_fn=model, score_device=device,
                quotient=args.quotient, size_cap=args.size_cap,
                signal=ward_signal if arm == "ward" else None)

        if device.type == "cuda":
            torch.cuda.empty_cache()
        red = compress(g, budget_ratio=ratio, mix=mix, cost_fn=model,
                       generator=torch.Generator().manual_seed(seed),
                       matching=arm, deletion="redundancy",
                       score_device=device, quotient=args.quotient,
                       schedule=schedules[key])
        achieved = model(red.graph.num_nodes, red.graph.num_edges, d) / c0
        rows, conn = evaluate(reference, red, device, args.depth, sample,
                              x_dev, deg_dev)

        configs.append({
            "seed": seed, "arm": arm, "matching": arm,
            "deletion": "redundancy",
            "budget_ratio": ratio, "mix": mix,
            "reached": red.reached,
            "achieved_ratio": achieved,
            "cost_error": achieved / ratio - 1.0,
            "num_contractions": red.num_contractions,
            "num_deletions": red.num_deletions,
            "n_nodes": red.graph.num_nodes, "n_edges": red.graph.num_edges,
            "node_ratio": red.graph.num_nodes / n,
            "edge_ratio": red.graph.num_edges / m,
            # the compressed graph can fall below the |V| range the budget was
            # fitted on; that is a caveat to report, not to assume away
            "in_fitted_span": lo_v <= red.graph.num_nodes <= hi_v,
            "connectivity": conn,
            "depth": rows,
        })
        deep = rows["degree"]
        print(f"{seed:>5}{arm:>11}{ratio:>8.2f}{mix:>6.2f}"
              f"{red.num_contractions:>8}{red.num_deletions:>9}"
              f"{red.graph.num_nodes:>8}{red.graph.num_edges:>9}"
              f"{achieved:>8.3f}{achieved / ratio - 1:>+8.2%}"
              f"{deep[0]['propagation_error']:>8.4f}"
              f"{deep[-1]['propagation_error']:>8.4f}"
              f"{rows['mean'][-1]['propagation_error']:>10.3g}"
              f"{deep[-1]['effective_rank_ratio']:>7.2f}"
              f"{conn['components']:>7}" + ("" if red.reached else "  UNREACHED"),
              flush=True)

    print(f"\ngrid done in {time.time() - started:.0f}s")

    def save(timing: list[dict]) -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "environment": env.capture(),
            "dataset": args.dataset, "quotient": args.quotient,
            "ward_weights": args.ward_weights,
            # The flag and the cap it resolved to. Recording only the flag
            # leaves `null` in every file that took the default, and the
            # default is a rule over |V| rather than a constant, so `null` is
            # not readable without knowing both the dataset and which default
            # was in the tree that day.
            "size_cap": args.size_cap,
            "size_cap_effective": (args.size_cap if args.size_cap is not None
                                   else default_size_cap()),
            "nodes": n, "edges": m,
            "dim": d, "feature_dim_full": int(x_full.size(1)),
            "depth": args.depth,
            "budget_model": model_meta, "floors": floors, "c0_ms": c0,
            "reference": {
                "connectivity": ref_conn,
                "effective_rank": [r["effective_rank"] for r in reference],
                "stable_rank": [r["stable_rank"] for r in reference],
            },
            "configs": configs,
            "timing": timing,
        }, indent=2))
        print(f"written to {args.out}")

    # Written before the timing pass as well as after it. The grid is the
    # expensive half and the timing pass is the fragile one; losing an hour of
    # structural results because a benchmark loop was interrupted is not a
    # trade worth making.
    save([])

    timing = []
    if not args.no_timing:
        if args.runtime_price == "measured":
            # `_timing_pass` validates a price against `time_layer`, a
            # forward-only layer benchmark. Under the measured price the
            # prediction is a whole TRAINING STEP, so the comparison is between
            # two different quantities and reports a ~+840% "error" that says
            # nothing about either. This module trains nothing, so there is no
            # training step here to measure against; the measured price is
            # validated in `scripts/calibrate_runtime.py`, where the training
            # steps actually live.
            print("\ntiming pass skipped: it compares a forward-layer "
                  "measurement against the prediction, and under "
                  "--runtime-price measured the prediction is a training step. "
                  "Validate that price with scripts/calibrate_runtime.py.")
            timing = []
        else:
            timing = _timing_pass(g, model, args, device, d, c0, n, m, ward_signal)
        save(timing)

    _summarise(configs, timing, floors[str(d)])
    return 0


def _timing_pass(g, model, args, device, d, c0, n, m, ward_signal=None) -> list[dict]:
    """Re-time one seed's configurations on the machine, in interleaved order.

    The platform check recorded 6.3% drift with no monotone trend, which is
    jitter rather than throttling. Jitter is common-mode and cancels once
    configurations are interleaved; a grouped order would let a slow patch of
    the run land entirely on one arm. Hence the shuffle.

    This pass builds its schedules with the caller's ``score_device``,
    ``quotient``, ``size_cap`` and ward signal, not with
    ``contraction_schedule``'s defaults. On the defaults it would (a) raise
    ``ValueError`` outright for the ``ward`` matching, which needs a signal --
    which is why no early recorded run carries ward timings -- and (b) for
    every other matching time a coarsening built under a DIFFERENT quotient and
    with no size cap, so the validation would compare the cost model against
    graphs the study never used.
    """
    print("\ntiming pass (interleaved)")
    seed = args.timing_seed
    jobs = [(arm, ratio, mix) for arm in args.matchings
            for ratio in args.budgets for mix in args.mixes]
    random.Random(0).shuffle(jobs)

    rows = []
    print(f"{'arm':>11}{'budget':>8}{'mix':>6}{'predicted':>11}{'measured':>10}"
          f"{'err':>8}{'cv':>8}{'peakMB':>9}")
    for arm, ratio, mix in jobs:
        schedule = contraction_schedule(
            g, generator=torch.Generator().manual_seed(1000 + seed),
            matching=arm, cost_fn=model, score_device=device,
            quotient=args.quotient, size_cap=args.size_cap,
            signal=ward_signal if arm == "ward" else None)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        red = compress(g, budget_ratio=ratio, mix=mix, cost_fn=model,
                       generator=torch.Generator().manual_seed(seed),
                       matching=arm, deletion="redundancy",
                       score_device=device, quotient=args.quotient,
                       schedule=schedule)
        predicted = model(red.graph.num_nodes, red.graph.num_edges, d)
        t, mem = time_layer(red.graph, device, d, args.warmup, args.repeats)
        peak = mem.get("peak_allocated", 0) / 1e6 if mem.get("supported") else float("nan")
        rows.append({
            "arm": arm, "budget_ratio": ratio, "mix": mix, "seed": seed,
            "n_nodes": red.graph.num_nodes, "n_edges": red.graph.num_edges,
            "predicted_ms": predicted, "measured_ms": t.median_ms,
            "relative_error": (predicted - t.median_ms) / t.median_ms,
            "cv": t.cv, "peak_allocated_mb": peak,
            "reached": red.reached,
        })
        print(f"{arm:>11}{ratio:>8.2f}{mix:>6.2f}{predicted:>11.3f}"
              f"{t.median_ms:>10.3f}{rows[-1]['relative_error']:>+8.1%}"
              f"{t.cv:>8.3f}{peak:>9.1f}", flush=True)
    return rows


def _summarise(configs: list[dict], timing: list[dict], floor: float) -> None:
    """Report against the four hypotheses, including when they fail."""
    print("\n" + "=" * 78)

    reached = [c for c in configs if c["reached"]]
    worst = max((abs(c["cost_error"]) for c in reached), default=float("nan"))
    print(f"budget binds: worst |achieved/target - 1| = {worst:.2%} "
          f"over {len(reached)} reached configurations")
    missed = [c for c in configs if not c["reached"]]
    if missed:
        ratios = sorted({c["budget_ratio"] for c in missed})
        print(f"  {len(missed)} configurations could not reach their budget "
              f"(ratios {ratios}); floor at this width is {floor:.3f}")
    out_of_span = [c for c in reached if not c["in_fitted_span"]]
    if out_of_span:
        lo = min(c["n_nodes"] for c in out_of_span)
        print(f"  CAVEAT: {len(out_of_span)} configurations fall below the |V| "
              f"range the budget was fitted on (down to {lo})")

    if timing:
        errs = [abs(r["relative_error"]) for r in timing if r["reached"]]
        print(f"\nmeasured vs predicted: median {np.median(errs):.1%}, "
              f"worst {max(errs):.1%} over {len(errs)} timed configurations")
        print("  epsilon should be set from this, not from the model's "
              "in-sample error")

    _rp_ablation(reached)

    for conv in ("degree", "mean"):
        print(f"\nhypotheses under the {conv} restriction/lifting pair:")
        _h_crossing(reached, conv)
        _h_geometry_disagreement(reached, conv)
        _h_sampling_beats_random(reached, conv)
        _h_rank_inflation(reached, conv)
    print("=" * 78)


def _rp_ablation(configs: list[dict]) -> None:
    """How much of the coarsening result is the restriction/lifting choice?

    Reported before the hypotheses because it conditions all of them: if the
    two conventions disagree by orders of magnitude, then any published
    comparison that fixes one without saying so is reporting the convention.
    """
    merged = [c for c in configs if c["mix"] > 0 and c["num_contractions"] > 0]
    if not merged:
        return
    ratios = [c["depth"]["mean"][-1]["propagation_error"]
              / max(c["depth"]["degree"][-1]["propagation_error"], 1e-12)
              for c in merged]
    pure = [c for c in configs if c["mix"] == 0.0]
    agree = max((abs(c["depth"]["mean"][-1]["propagation_error"]
                     - c["depth"]["degree"][-1]["propagation_error"])
                 for c in pure), default=0.0)
    print(f"\nrestriction/lifting ablation over {len(merged)} coarsening "
          "configurations, at the deepest step:")
    print(f"  mean/broadcast error is {min(ratios):.0f}x to {max(ratios):.0f}x "
          "the degree-isometric error")
    print(f"  the two agree to {agree:.2e} on pure deletion, as they must "
          "(nothing is merged)")


def _pick(configs, **kw):
    return [c for c in configs if all(c[k] == v for k, v in kw.items())]


def _h_crossing(configs: list[dict], conv: str) -> None:
    """Do the per-depth curves of the two pure families cross?"""
    arms = {c["arm"] for c in configs}
    base = "cost" if "cost" in arms else sorted(arms)[0]
    crossed = []
    for ratio in sorted({c["budget_ratio"] for c in configs}):
        dele = _pick(configs, arm=base, budget_ratio=ratio, mix=0.0)
        cont = _pick(configs, arm=base, budget_ratio=ratio, mix=1.0)
        if not dele or not cont:
            continue
        diff = [float(np.mean([c["depth"][conv][j]["propagation_error"] for c in dele])
                      - np.mean([c["depth"][conv][j]["propagation_error"] for c in cont]))
                for j in range(len(dele[0]["depth"][conv]))]
        nonzero = [(j, np.sign(v)) for j, v in enumerate(diff) if v != 0]
        if len({s for _, s in nonzero}) > 1:
            first = nonzero[0][1]
            at = next(j for j, s in nonzero if s != first) + 1
            crossed.append((ratio, at, diff[0], diff[-1]))
    if crossed:
        print("  [1] CROSSING reproduces:")
        for ratio, at, first, last in crossed:
            print(f"      budget {ratio}: deletion-minus-contraction goes "
                  f"{first:+.4f} at depth 1 to {last:+.4f} at the deepest step, "
                  f"crossing at depth {at}")
    else:
        print("  [1] NO CROSSING at any budget. The one-step criterion is not "
              "misleading here; the claim stays synthetic-only.")


def _h_geometry_disagreement(configs: list[dict], conv: str) -> None:
    """Do the geometry measures rank compressions differently?"""
    keys = ("effective_rank_ratio", "stable_rank_ratio", "spectrum_js",
            "gram_distortion", "cka")
    deepest = [c for c in configs if c["depth"][conv]]
    if len(deepest) < 4:
        return
    spreads = {}
    for k in keys:
        vals = [c["depth"][conv][-1][k] for c in deepest]
        spreads[k] = (min(vals), max(vals))
    order = {k: [c["depth"][conv][-1][k] for c in deepest] for k in keys}
    ranks = {k: np.argsort(np.argsort(v)) for k, v in order.items()}
    disagree = max(
        float(np.mean(np.abs(ranks[a] - ranks[b])))
        for i, a in enumerate(keys) for b in keys[i + 1:]
    )
    print(f"  [2] geometry measures at the deepest step, over {len(deepest)} "
          "configurations:")
    for k, (lo, hi) in spreads.items():
        span = f" ({hi / lo:.1f}x)" if lo > 0 else ""
        print(f"      {k:>22}: {lo:.4g} .. {hi:.4g}{span}")
    print(f"      worst mean rank disagreement between two measures: "
          f"{disagree:.1f} positions of {len(deepest)}")


def _h_sampling_beats_random(configs: list[dict], conv: str) -> None:
    """Does each matching beat the random control it is matched on cost against?

    Deletion is held at redundancy sampling throughout, so any difference here
    is the matching alone. Run 1 conflated the two by flipping one flag for
    both families, which made the intermediate mixes uninterpretable.
    """
    arms = sorted({c["arm"] for c in configs} - {"random"})
    if not arms:
        return
    print("  [3] matching vs the random control at the deepest step "
          "(deletion fixed at redundancy):")
    for arm in arms:
        wins = losses = 0
        detail = []
        for ratio in sorted({c["budget_ratio"] for c in configs}):
            for mix in sorted({c["mix"] for c in configs}):
                if mix == 0.0:
                    continue        # no matching happens; nothing to compare
                h = _pick(configs, arm=arm, budget_ratio=ratio, mix=mix)
                r = _pick(configs, arm="random", budget_ratio=ratio, mix=mix)
                if not h or not r:
                    continue
                eh = np.mean([c["depth"][conv][-1]["propagation_error"] for c in h])
                er = np.mean([c["depth"][conv][-1]["propagation_error"] for c in r])
                wins, losses = (wins + 1, losses) if eh < er else (wins, losses + 1)
                if mix == 1.0:
                    detail.append((ratio, eh, er))
        verdict = "BEATS" if wins > losses else "LOSES TO"
        print(f"      {arm:>8} {verdict} random: {wins} wins, {losses} losses")
        for ratio, eh, er in detail:
            print(f"          budget {ratio} pure contraction: "
                  f"{arm} {eh:.4f} vs random {er:.4f}")


def _h_rank_inflation(configs: list[dict], conv: str) -> None:
    """Does effective rank rise while the graph falls apart?"""
    bad = [c for c in configs
           if c["depth"][conv][-1]["effective_rank_ratio"] > 1.0
           and c["connectivity"]["components"] > 1]
    if bad:
        worst = max(bad, key=lambda c: c["depth"][conv][-1]["effective_rank_ratio"])
        print(f"  [4] RANK INFLATION reproduces in {len(bad)} configurations. "
              f"Worst: budget {worst['budget_ratio']} mix {worst['mix']} "
              f"{worst['arm']}, rank ratio "
              f"{worst['depth'][conv][-1]['effective_rank_ratio']:.2f} with "
              f"{worst['connectivity']['components']} components and "
              f"{worst['connectivity']['isolated']} isolated nodes")
    else:
        rose = [c for c in configs if c["depth"][conv][-1]["effective_rank_ratio"] > 1.0]
        print(f"  [4] no rank inflation with disconnection "
              f"({len(rose)} configurations raised rank while staying connected)")


if __name__ == "__main__":
    raise SystemExit(main())
