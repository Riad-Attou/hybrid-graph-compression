"""Fit the cost model and compute the sparsification floor.

This is the thesis's critical path. Until it has run on the machine that will
produce the experiments, every budget is a placeholder and no comparison
between the two reduction families is controlled.

What it does:

1.  Times a GCN layer over a grid of (|V|, |E|, d), separating the transform
    from the aggregation and also timing the unmodified layer.
2.  Fits the nested variants M1..M4 and selects the simplest one whose
    HELD-OUT error is acceptable. In-sample R2 is near 1 for almost any
    variant here and must not be used to choose.
3.  Reports the sparsification floor per configuration -- the budget below
    which pure edge deletion is ineligible rather than merely worse.

    python scripts/calibrate.py --device cuda --out results/calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hgc import contention, cost, env, profiling  # noqa: E402
from hgc.graphs import stochastic_block  # noqa: E402
from hgc.propagate import normalised_adjacency  # noqa: E402

# The grid is judged by its own readings before its fit is believed. A layer
# time whose CV is 30% carries no information about a coefficient; a fit over
# such readings can still score well, because the grid spans orders of
# magnitude and the noise averages out of an aggregate error. That is exactly
# how a budget gets produced on a server where every GPU is held by another
# account.
NOISE_CEILING = 0.10

# Recorded in every fit, because it is what makes two platforms comparable or
# not: the simplest variant under the threshold, NOT the lowest-error one.
SELECTION_RULE = "simplest variant with cross-validated medAPE < 10%"


def budget_verdict(usable: list[dict], machine: dict | None,
                   allow_contended: bool = False) -> str | None:
    """Why these readings must not be used as a budget, or ``None``.

    Two independent faults, reported together so that fixing one does not
    hide the other: readings that are mostly noise, and a device that was
    shared or throttled while they were taken. The second is usually the
    cause of the first, but either alone is disqualifying.

    A missing machine record is not a clean one -- it simply says nothing,
    and every calibration written before the machine record existed has none.
    """
    reasons: list[str] = []

    cvs = sorted(r["layer_cv"] for r in usable if "layer_cv" in r)
    if cvs:
        median_cv = cvs[len(cvs) // 2] if len(cvs) % 2 else (
            cvs[len(cvs) // 2 - 1] + cvs[len(cvs) // 2]) / 2
        if median_cv > NOISE_CEILING:
            reasons.append(
                f"the median kept reading has CV {median_cv:.1%}, above the "
                f"{NOISE_CEILING:.0%} ceiling -- the readings are noise, "
                f"whatever the fit scores")

    verdict = (machine or {}).get("verdict")
    if not allow_contended and verdict in ("shared_device", "throttled"):
        shared = (machine or {}).get("foreign_on_device") or []
        who = f" with pid {','.join(str(p) for p in shared)}" if shared else ""
        reasons.append(
            f"the device was {verdict.replace('_', ' ')}{who} while the grid "
            f"was timed")

    return "; ".join(reasons) if reasons else None


# nested variants, simplest first
VARIANTS: dict[str, tuple[str, ...]] = {
    "M1_proposal": ("E_dout", "V_din_dout"),
    "M2_intercept": ("t0", "E_dout", "V_din_dout"),
    "M3_full": ("t0", "E", "E_dout", "V_din_dout", "V_dout"),
}


def grid(nodes: list[int], degrees: list[float], dims: list[int]):
    for n in nodes:
        for k in degrees:
            for d in dims:
                yield n, k, d


def measure(device: torch.device, n: int, avg_degree: float, d: int,
            warmup: int, repeats: int) -> dict:
    p = min(0.9, avg_degree / max(1, n - 1))
    g = stochastic_block(n=n, d=d, n_blocks=8, p_in=p * 2, p_out=p / 4, seed=0)

    s = normalised_adjacency(g).to(device)
    x = g.x.to(device)
    w = torch.randn(d, d, device=device)

    def transform() -> torch.Tensor:
        return x @ w

    def aggregate() -> torch.Tensor:
        return torch.sparse.mm(s, x)

    def layer() -> torch.Tensor:
        return torch.sparse.mm(s, x @ w)

    kw = dict(device=device, warmup=warmup, repeats=repeats)
    t_layer = profiling.benchmark(layer, **kw)
    return {
        "nodes": g.num_nodes,
        "edges": g.num_edges,
        "avg_degree": 2 * g.num_edges / g.num_nodes,
        "dim": d,
        "transform_ms": profiling.benchmark(transform, **kw).median_ms,
        "aggregate_ms": profiling.benchmark(aggregate, **kw).median_ms,
        "layer_ms": t_layer.median_ms,
        "layer_cv": t_layer.cv,
    }


def build_parser() -> argparse.ArgumentParser:
    """The forward-layer calibration's command-line options."""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--nodes", type=int, nargs="+", default=[32000, 100000, 200000])
    p.add_argument("--degrees", type=float, nargs="+", default=[8, 30, 80])
    p.add_argument("--dims", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--repeats", type=int, default=60)
    p.add_argument("--min-ms", type=float, default=0.30,
                   help="drop configurations faster than this; below it the "
                        "GPU is unsaturated and no work-proportional model applies")
    p.add_argument("--l2-mb", type=float, default=None,
                   help="L2 cache size in MB; defaults to the device's. "
                        "Configurations whose activation matrix fits in L2 get "
                        "cache reuse and obey different scaling, so they are "
                        "excluded from the fit")
    p.add_argument("--allow-contended", action="store_true",
                   help="fit anyway on a shared or throttled device. The "
                        "coefficients then describe two workloads sharing one "
                        "GPU; nothing downstream will accept the file")
    p.add_argument("--out", type=Path, default=Path("results/calibration.json"))
    return p


def main() -> int:
    p = build_parser()
    args = p.parse_args()

    try:
        device = profiling.resolve_device(args.device)
    except profiling.DeviceUnavailable as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2
    record = env.capture()
    print(f"device: {record.get('device_name', record['platform'])}")

    rows: list[dict] = []
    combos = list(grid(args.nodes, args.degrees, args.dims))
    # What the machine was doing while the grid was timed. platform_check and
    # gnn.py carry this too; a calibration without it lets a contended fit
    # reach the results directory unnoticed.
    watcher = contention.Watcher(device, interval_s=2.0,
                                 enabled=device.type == "cuda").start()
    try:
        for i, (n, k, d) in enumerate(combos, 1):
            r = measure(device, n, k, d, args.warmup, args.repeats)
            rows.append(r)
            print(f"[{i:>3}/{len(combos)}] |V|={r['nodes']:>6} |E|={r['edges']:>8} "
                  f"d={d:>4}  layer {r['layer_ms']:8.4f} ms  CV {r['layer_cv']:.1%}")
    finally:
        watcher.stop()
    machine = watcher.report
    print(f"\nmachine: {contention.format_report(machine)}")

    # ── validity domain ─────────────────────────────────────────────────────
    # Two exclusions, for two different physical reasons.
    #
    #   below --min-ms   the GPU is unsaturated: time is set by kernel launch
    #                    and occupancy, not by work.
    #   working set < L2 the activation matrix fits in cache, so the layer is
    #                    compute-bound and reuses data. Above L2 it is
    #                    bandwidth-bound. One linear model cannot span that
    #                    transition, and residuals become monotone in |V| if
    #                    you try.
    #
    # Real experiments live above L2 (ogbn-arxiv at d=128 is ~87 MB), so this
    # is the regime worth calibrating -- but the boundary must be REPORTED,
    # because a coefficient fitted here does not describe smaller graphs.
    l2_mb = args.l2_mb
    if l2_mb is None and device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        l2_mb = getattr(props, "L2_cache_size", 0) / 1e6 or 24.0
    l2_mb = l2_mb or 24.0

    for r in rows:
        r["working_set_mb"] = r["nodes"] * r["dim"] * 4 / 1e6

    usable = [r for r in rows
              if r["layer_ms"] >= args.min_ms and r["working_set_mb"] >= l2_mb]
    slow = sum(1 for r in rows if r["layer_ms"] < args.min_ms)
    cached = sum(1 for r in rows
                 if r["layer_ms"] >= args.min_ms and r["working_set_mb"] < l2_mb)

    print(f"\nvalidity domain (L2 = {l2_mb:.0f} MB): keeping {len(usable)}/{len(rows)}")
    if slow:
        print(f"  {slow:>3} dropped as unsaturated (< {args.min_ms:.2f} ms)")
    if cached:
        print(f"  {cached:>3} dropped as cache-resident (working set < L2)")
    if usable:
        ws = [r["working_set_mb"] for r in usable]
        print(f"  fitted domain: working set {min(ws):.0f}-{max(ws):.0f} MB, "
              f"|V| {min(r['nodes'] for r in usable)}-{max(r['nodes'] for r in usable)}, "
              f"d {min(r['dim'] for r in usable)}-{max(r['dim'] for r in usable)}")
        print("  Coefficients apply INSIDE this domain only. State it in the thesis.")
    noisy = [r for r in usable if r["layer_cv"] > NOISE_CEILING]
    if noisy:
        print(f"  WARNING: {len(noisy)} kept configurations still have "
              f"CV > {NOISE_CEILING:.0%}.")
    if len(usable) < 12:
        print("  too few usable points to fit reliably. Widen the grid "
              "(--nodes/--degrees) and re-run.")
        return 1

    # ── fit, selected by k-fold cross-validation ────────────────────────────
    y = [r["layer_ms"] for r in usable]
    v = [r["nodes"] for r in usable]
    e = [r["edges"] for r in usable]
    d_ = [r["dim"] for r in usable]

    rng = np.random.default_rng(0)
    order = rng.permutation(len(usable))
    folds = np.array_split(order, min(5, len(usable)))

    def subset(a, ix):
        return [a[i] for i in ix]

    print("\nnested model comparison (5-fold CV; held-out is what decides):")
    results: dict[str, dict] = {}
    for name, terms in VARIANTS.items():
        errs = []
        for k in range(len(folds)):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(len(folds)) if j != k])
            f = cost.fit(subset(y, tr), subset(v, tr), subset(e, tr),
                         subset(d_, tr), subset(d_, tr), terms=terms)
            pred = cost.design_matrix(subset(v, te), subset(e, te), subset(d_, te),
                                      subset(d_, te), terms=terms) @ np.array(
                [f.model.coef[t] for t in terms])
            act = np.array(subset(y, te))
            errs.append(np.median(np.abs(pred - act) / np.maximum(act, 1e-30)))
        full = cost.fit(y, v, e, d_, d_, terms=terms)
        cv_err = float(np.mean(errs))
        results[name] = {"coef": full.model.coef, "in_sample_r2": full.r2,
                         "in_sample_medape": full.median_ape,
                         "cv_medape": cv_err,
                         "cv_fold_spread": float(np.std(errs))}
        print(f"  {name:<14} in-sample medAPE={full.median_ape:7.2%}"
              f"   CV medAPE={cv_err:7.2%} (+/- {np.std(errs):.2%})")

    chosen = next((n for n in VARIANTS if results[n]["cv_medape"] < 0.10),
                  min(results, key=lambda n: results[n]["cv_medape"]))
    best = min(results, key=lambda n: results[n]["cv_medape"])
    print(f"\nselected: {chosen}  ({SELECTION_RULE})")
    if best != chosen:
        # Two platforms priced on different functional forms is a decision, not
        # a default. Say so here rather than leaving it to be discovered in the
        # JSON.
        print(f"  note: {best} scores {results[best]['cv_medape']:.2%} against "
              f"{chosen}'s {results[chosen]['cv_medape']:.2%}. Parsimony wins "
              f"under this rule; another machine may select differently.")
    if results[chosen]["cv_medape"] >= 0.10:
        print("  no variant reached 10% cross-validated error. Do NOT use this as a\n"
              "  budget yet. Check, in order: timing noise (platform_check), whether\n"
              "  the grid spans enough independent variation in |V|, |E| and d, and\n"
              "  only then whether the model needs another term.")

    model = cost.CostModel(results[chosen]["coef"], calibrated=True)

    # ── the minimum reachable budget of pure deletion ───────────────────────
    print("\nsparsification floor (lowest budget pure deletion can reach):")
    floors = []
    for r in usable:
        if r["dim"] in (64, 128):
            fl = cost.sparsification_floor(model, r["nodes"], r["edges"], r["dim"])
            floors.append({**{k: r[k] for k in ("nodes", "edges", "avg_degree", "dim")},
                           "floor": fl})
    for f in sorted(floors, key=lambda z: z["floor"])[:12]:
        verdict = "contested" if f["floor"] < 0.8 else "deletion barely eligible"
        print(f"  k={f['avg_degree']:6.1f} d={f['dim']:>4}  floor={f['floor']:.3f}  {verdict}")

    refusal = budget_verdict(usable, machine, args.allow_contended)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"environment": record, "contention": machine,
         "measurements": rows, "fits": results,
         "selected": chosen, "selection_rule": SELECTION_RULE,
         "floors": floors,
         "usable_as_budget": refusal is None, "refusal": refusal,
         "validity_domain": {
             "min_ms": args.min_ms, "l2_mb": l2_mb, "n_usable": len(usable),
             "working_set_mb": [min(r["working_set_mb"] for r in usable),
                                max(r["working_set_mb"] for r in usable)],
         }}, indent=2))
    print(f"\nwritten to {args.out}")

    # The file is written either way: it is the evidence for why this machine
    # cannot be priced yet, and throwing it away means measuring again to say
    # the same thing. What it must not do is look like a budget.
    if refusal is not None:
        print(f"\nNOT USABLE AS A BUDGET: {refusal}.\n"
              f"  The cross-validated error above does not contradict this --\n"
              f"  it is an aggregate over a grid spanning orders of magnitude,\n"
              f"  and per-reading noise averages out of it. Claim a free device\n"
              f"  with CUDA_VISIBLE_DEVICES and re-run, or pass --allow-contended\n"
              f"  to keep the fit and accept that it describes a shared machine.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
