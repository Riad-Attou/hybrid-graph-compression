"""Per-arm budget map: the nominal budget that reaches a target MEASURED runtime.

The measured runtime price is affine in ``(|V|, |E|)``, and on the RTX 4060 no
such price describes every graph family the comparison table uses:
at a nominal 0.80 on ogbn-arxiv, pure pair-merging arms (Loukas, JC, random
matching, Ward at cap 4) measure 0.735-0.752 of the uncompressed step while
random and redundancy deletion measure 0.796. It is structural, not noise --
the same graph timed twice differs by 0.06% -- and not a count effect either:
at identical ``|V|`` and ``|E|``, effective-resistance deletion runs 4% slower
than random deletion. Sparse multiplication cost depends on which edges
survive, which the thesis itself says (irregular memory traffic is "not a
simple function of non-zero count").

So each arm gets its own measured curve instead of a shared price. A timing
ladder (``run_price_ladder_arxiv.sh``) runs every arm at the nominal rungs on
the current price, with the uncompressed anchor in the same session; each
arm's achieved ratio is its median step over the anchor's. This inverts that
curve by linear interpolation: for a target ratio it returns the nominal
budget whose graph measures that ratio. ``gnn.py --budget-map`` then builds
each arm at its own nominal budget and records the target as ``budget_ratio``,
so every arm lands on the same measured runtime by construction -- and the
sweep's own step times check it out of sample.

    python scripts/budget_map.py            # build, validate, write the map
    python scripts/budget_map.py --dataset flickr   # Flickr's, from its own ladder

Validation, printed: predict job 2's independently timed arms (hours later,
their own anchor) from the ladder's curves.

CLOCK. A sweep's first minutes run on a GPU that has not reached its steady
temperature: the first ladder runs of one session sat at 62-70 C and
1630-1718 MHz against a steady 74-76 C and ~1550 MHz, so the same deletion graph
measured 2.1% faster there than hours later. The ogbn-arxiv map was built with
each step scaled to the anchor runs' clock at an elasticity estimated from
graphs timed in two journals (0.209), and ``CONFIGS`` keeps that so the shipped
map still rebuilds exactly. The scaling is NOT a valid reading
(scripts/clock_audit.py): under the RTX 4060 Laptop GPU's 55 W cap each graph's
clock is set by its own workload, so within a steady session it biases graphs
against each other. Read new maps raw (``clock_normalise: False``) and guard
against drift with a repeated anchor instead, as Flickr's does.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"

LADDER = ["price_ladder_arxiv_deletion", "price_ladder_arxiv_ward4",
          "price_ladder_arxiv_ward14111", "price_ladder_arxiv_external",
          "price_ladder_arxiv_dspar"]

#: A journal that carries budget-1.00 rows of its own is read against THAT
#: anchor: it was timed in another session, and a ratio is only meaningful
#: against the uncompressed step of its own session. Journals without one --
#: the first ladder session's Ward and external journals -- use the ladder's
#: anchor, which is the deletion journal's; so adding a journal changes no
#: existing arm.

#: How far below the lowest measured point a target may be extrapolated, in
#: achieved-ratio units. The curves are near-linear, but a map is a
#: measurement, and beyond this it would be a guess.
MAX_EXTRAPOLATION = 0.02


def arm_key(*, dataset: str, arch: str, depth: int, matching: str, mix: float,
            deletion: str, reweight: str, size_cap) -> str:
    """One arm, as the map names it. At mix 0 the matching is never consulted,
    so it is not part of the key; the cap is part of it only for Ward, the one
    arm it reaches on these budgets."""
    m = "*" if mix <= 0.0 else matching
    cap = size_cap if (mix > 0.0 and matching == "ward") else None
    return (f"{dataset}|{arch}|d{depth}|{m}|mix{mix:g}|{deletion}|{reweight}"
            f"|cap{cap}")


def nominal_for(points: list[list[float]], target: float) -> tuple[float, bool]:
    """Invert an arm's curve: the nominal budget whose graph measures ``target``.

    ``points`` are ``[nominal, achieved]`` pairs including ``[1.0, 1.0]``.
    Returns ``(nominal, extrapolated)``. Refuses a curve that is not strictly
    increasing -- inverting a non-monotone measurement would pick an arbitrary
    branch -- and a target further than :data:`MAX_EXTRAPOLATION` below it.
    """
    # Monotonicity is checked in NOMINAL order, which is what it is a property
    # of: sorting by achieved first would make any curve look increasing.
    by_nominal = sorted((float(b), float(a)) for b, a in points)
    ach_in_order = [a for _, a in by_nominal]
    if any(x >= y for x, y in zip(ach_in_order, ach_in_order[1:])):
        raise ValueError(f"curve is not strictly increasing: {by_nominal}")
    pts = [(a, b) for b, a in by_nominal]                    # (achieved, nominal)
    ach = [a for a, _ in pts]
    if target > ach[-1]:
        raise ValueError(f"target {target} above the anchor {ach[-1]}")
    if target < ach[0] - MAX_EXTRAPOLATION:
        raise ValueError(f"target {target} is more than {MAX_EXTRAPOLATION} "
                         f"below the lowest measured point {ach[0]:.4f}")
    lo = 0 if target < ach[0] else max(i for i, a in enumerate(ach) if a <= target)
    lo = min(lo, len(pts) - 2)
    (a0, b0), (a1, b1) = pts[lo], pts[lo + 1]
    return b0 + (target - a0) * (b1 - b0) / (a1 - a0), target < ach[0]


def load(stem: str) -> list[dict]:
    rows = []
    path = RESULTS / f"{stem}.jsonl"
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r.get("error") and r.get("step_ms"):
            rows.append(r)
    return rows


#: Journals whose rows, beside the ladder's, time the SAME graphs at a
#: different time: the mix-0 deletion arms and the anchor are seeded
#: identically in both, so they identify the clock elasticity.
CROSS = ["arxiv_runtime_cap4", "arxiv_runtime_cap14111"]

#: Each dataset's map: the timing ladder's journals (the first carries the
#: same-session anchor), the journals that time some of the same graphs again
#: at another clock, and -- where the nominal budgets sit on a dataset's own
#: measured price rather than the shared one -- that price's file and key.
#: Flickr's ladder carries the edgeless graph too, so its measured floor comes
#: from the same session, and repeats the anchor and the edgeless graph at the
#: end of the session in its own journal, which is where its clock elasticity
#: comes from.
CONFIGS = {
    # Built clock-normalised, and kept so: the ogbn-arxiv comparison block ran
    # on this map. Its audit reads the same runs raw (scripts/clock_audit.py).
    "ogbn-arxiv": {"ladder": LADDER, "cross": CROSS,
                   "out": "budget_map_arxiv.json",
                   "targets": [0.95, 0.90, 0.85, 0.80, 0.76]},
    "flickr": {"ladder": ["price_ladder_flickr_deletion", "price_ladder_flickr_ward4",
                          "price_ladder_flickr_randmatch", "price_ladder_flickr_external"],
               "cross": ["price_ladder_flickr_repeat"],
               "out": "budget_map_flickr.json",
               "calibration": "runtime_calibration_flickr.json",
               "calibration_key": "flickr gcn hidden256 depth2",
               "elasticity_fallback": "budget_map_arxiv.json",
               # Under the RTX 4060 Laptop GPU's 55 W cap each graph's SM clock
               # is set by its own power draw: in one session the edgeless
               # graph ran at 1642-1789 MHz against the anchor's 1796-1834,
               # and its two timings gave a clock elasticity of -0.39 where the
               # anchor's gave +0.78. Scaling every row by its clock then
               # biases graphs against each other, so Flickr's map reads raw
               # same-session ratios, records the elasticity it measured, and
               # instead REFUSES a session that drifted -- the anchor timed
               # first and last more than 1% apart, or the floor more than a
               # point.
               "clock_normalise": False,
               "max_anchor_drift": 0.01, "max_floor_drift": 0.01},
}


def clock_of(r: dict) -> float | None:
    return (r.get("contention") or {}).get("sm_clock_mhz_median")


def elasticity(ladder: list[str] = LADDER, cross: list[str] = CROSS,
               fallback: float | None = None) -> tuple[float, list[tuple]]:
    """Step-time elasticity to the SM clock, from graphs timed twice.

    For each graph present in the ladder and in a cross journal (same
    ``|V|``, ``|E|``, deletion strategy and budget), the log ratio of median
    step times over the log ratio of median clocks. Pairs whose clocks differ
    by under 2% say nothing and are dropped.
    """
    def cells(stems):
        out: dict[tuple, list[dict]] = {}
        for s in stems:
            for r in load(s):
                if r["mix"] == 0 or r["budget_ratio"] == 1.0:
                    k = (r["budget_ratio"], r.get("deletion"), r["n_nodes"], r["n_edges"])
                    out.setdefault(k, []).append(r)
        return out
    import math
    a, b = cells(ladder), cells(cross)
    pairs = []
    # An edgeless row's budget is None (`gnn.edgeless_identity`), so the key
    # is ordered with None last rather than compared against a float.
    for k in sorted(set(a) & set(b), key=lambda k: (k[0] is None, k[0] or 0.0, *k[1:])):
        ta = statistics.median(r["step_ms"] for r in a[k])
        tb = statistics.median(r["step_ms"] for r in b[k])
        ca = statistics.median(clock_of(r) for r in a[k])
        cb = statistics.median(clock_of(r) for r in b[k])
        if abs(math.log(ca / cb)) < 0.02:
            continue
        pairs.append((k, ta, tb, ca, cb, -math.log(ta / tb) / math.log(ca / cb)))
    if not pairs:
        # Where no graph's two timings differ in clock by 2%, the elasticity is
        # unidentified -- and nearly irrelevant, since the normalisation it
        # scales is as small. A dataset may then carry this machine's value
        # from another map, and the map says so.
        if fallback is not None:
            return fallback, []
        raise SystemExit("FATAL: no graph timed twice at different clocks")
    return statistics.median(e for *_, e in pairs), pairs


def key_of(r: dict) -> str:
    return arm_key(dataset=r["dataset"], arch=r["arch"], depth=r["depth"],
                   matching=r["matching"], mix=r["mix"],
                   deletion=r.get("deletion", "redundancy"),
                   reweight=r.get("reweight", "none"), size_cap=r.get("size_cap"))


def normalised(r: dict, c_ref: float, e: float) -> float:
    """``step_ms`` at the reference clock: a faster clock is scaled up."""
    return r["step_ms"] * (clock_of(r) / c_ref) ** e


def build(ladder: list[str] = LADDER, cross: list[str] = CROSS,
          price_floor: float | None = None,
          price: str = "runtime_calibration.json",
          fallback: float | None = None, normalise: bool = True) -> dict:
    # Without normalisation the elasticity is only reported, so a session
    # whose clocks never moved 2% is not an error.
    if not normalise and fallback is None:
        fallback = 0.0
    e, pairs = elasticity(ladder, cross, fallback)
    measured_e = e
    if not normalise:
        e = 0.0
    by_journal = {s: load(s) for s in ladder}
    anchor_rows = [r for r in by_journal[ladder[0]] if r["budget_ratio"] == 1.0]
    if len(anchor_rows) < 2:
        raise SystemExit("FATAL: the ladder carries fewer than two anchor runs")
    c_ref = statistics.median(clock_of(r) for r in anchor_rows)
    t0 = statistics.median(normalised(r, c_ref, e) for r in anchor_rows)
    # The edgeless graph, where the ladder carries it (`gnn.py --no-edges`,
    # budget_ratio None): its step over the same-session anchor is the
    # MEASURED minimum reachable budget, and the point every deletion curve
    # ends on.
    edgeless = [r for r in by_journal[ladder[0]] if r["budget_ratio"] is None]
    measured_floor = (statistics.median(normalised(r, c_ref, e) for r in edgeless) / t0
                      if edgeless else None)
    # A ladder that times the anchor and the edgeless graph again at the end
    # (Flickr's repeat journal) gives the floor twice; the map uses their mean
    # and reports how far the session drifted between them.
    drift = {}
    end = [r for s in cross for r in load(s)]
    end_anchor = [r for r in end if r["budget_ratio"] == 1.0]
    end_edgeless = [r for r in end if r["budget_ratio"] is None]
    if edgeless and end_anchor and end_edgeless:
        c_end = statistics.median(clock_of(r) for r in end_anchor)
        t_end = statistics.median(normalised(r, c_end, e) for r in end_anchor)
        floor_end = statistics.median(normalised(r, c_end, e) for r in end_edgeless) / t_end
        drift = {"floor_start": measured_floor, "floor_end": floor_end,
                 "anchor_drift": statistics.median(r["step_ms"] for r in end_anchor)
                 / statistics.median(r["step_ms"] for r in anchor_rows) - 1}
        measured_floor = (measured_floor + floor_end) / 2
    cells: dict[str, dict[float, list[float]]] = {}
    for stem, rows in by_journal.items():
        own = [r for r in rows if r["budget_ratio"] == 1.0]
        if own and stem != LADDER[0]:
            if len(own) < 2:
                raise SystemExit(f"FATAL: {stem} carries a single anchor run")
            c_j = statistics.median(clock_of(r) for r in own)
            t_j = statistics.median(normalised(r, c_j, e) for r in own)
        else:
            c_j, t_j = c_ref, t0
        for r in rows:
            if r["budget_ratio"] in (1.0, None):
                continue
            cells.setdefault(key_of(r), {}).setdefault(r["budget_ratio"], []).append(
                normalised(r, c_j, e) / t_j)
    arms = {}
    for k, by_b in sorted(cells.items()):
        pts = [[1.0, 1.0]] + [[b, statistics.median(v)] for b, v in sorted(by_b.items())]
        # A deletion arm cannot be built below its price's floor, where it IS
        # the edgeless graph. That point closes its curve, so a target just
        # above the measured floor is interpolated rather than extrapolated past
        # what deletion can build. At mix 0 the matching is never consulted,
        # which is why the key carries "|mix0|" for every deletion arm.
        if price_floor is not None and measured_floor is not None and "|mix0|" in k:
            pts.append([price_floor, measured_floor])
        nominal_for(pts, pts[1][1])        # refuses a non-monotone curve now
        arms[k] = {"points": pts}
    extra = dict(drift)
    if not normalise:
        extra.update(clock_normalised=False, clock_elasticity_measured=measured_e)
    if measured_floor is not None:
        extra.update(measured_floor=measured_floor, edgeless_runs=len(edgeless))
    if price_floor is not None:
        extra["price_floor"] = price_floor
    return {"made": str(date.today()), "sources": ladder, "anchor_ms": t0,
            "anchor_runs": len(anchor_rows), "reference_clock_mhz": c_ref,
            "clock_elasticity": e,
            "elasticity_pairs": [[list(map(str, k)), ta, tb, ca, cb, x]
                                 for k, ta, tb, ca, cb, x in pairs],
            "device": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "note": f"nominal budgets on the measured price of {price}; "
                    "achieved = median clock-normalised step / same-session anchor",
            **extra, "arms": arms}


def validate(m: dict) -> None:
    """Predict job 2's independently timed arms from the ladder's curves."""
    print("out of sample: job 2's measured-price journals, own anchors, same clock "
          "normalisation (the elasticity pairs use these journals, so the "
          "deletion rows here are a consistency check, the Ward rows are not)")
    e, c_ref = m["clock_elasticity"], m["reference_clock_mhz"]
    for stem in CROSS:
        rows = load(stem)
        t0 = statistics.median(normalised(r, c_ref, e) for r in rows
                               if r["budget_ratio"] == 1.0)
        for r_key in sorted({key_of(r) for r in rows if r["budget_ratio"] != 1.0}):
            if r_key not in m["arms"]:
                continue
            pts = {b: a for b, a in m["arms"][r_key]["points"]}
            for b in sorted({r["budget_ratio"] for r in rows if key_of(r) == r_key
                             and r["budget_ratio"] in pts and r["budget_ratio"] != 1.0}):
                got = statistics.median(normalised(r, c_ref, e) / t0 for r in rows
                                        if key_of(r) == r_key and r["budget_ratio"] == b)
                print(f"  {r_key:52s} nominal {b}: ladder {pts[b]:.3f}  "
                      f"job 2 {got:.3f}  diff {(got - pts[b]) * 100:+.2f} pts")


def linearity(m: dict, ladder: list[str]) -> None:
    """The open check for a small graph: is its step inside the step
    model's validity domain? A launch-bound step would not move with the edge
    count, so random deletion's curve would sit flat above the straight line
    from the edgeless graph to the anchor. Printed, per rung, as the measured
    ratio against that line."""
    e, c_ref, t0, floor = (m["clock_elasticity"], m["reference_clock_mhz"],
                           m["anchor_ms"], m["measured_floor"])
    rows = [r for r in load(ladder[0]) if r.get("deletion") == "random"
            and r["mix"] == 0 and r["budget_ratio"] not in (1.0, None)]
    print(f"validity: anchor {t0:.2f} ms, measured floor {floor:.4f}; random "
          f"deletion against the straight line from edgeless to anchor:")
    for b in sorted({r["budget_ratio"] for r in rows}, reverse=True):
        cell = [r for r in rows if r["budget_ratio"] == b]
        got = statistics.median(normalised(r, c_ref, e) / t0 for r in cell)
        kept = cell[0]["n_edges"] / cell[0]["m_original"]
        line = floor + (1 - floor) * kept
        print(f"   nominal {b}: keeps {100 * kept:5.1f}% of edges, measured {got:.4f}, "
              f"line {line:.4f}, off by {100 * (got - line):+.2f} pts")


def build_parser() -> argparse.ArgumentParser:
    """The budget map's command-line options."""
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=sorted(CONFIGS), default="ogbn-arxiv")
    p.add_argument("--prefix", default="",
                   help="journal-name prefix (smoke_, preflight_): reads and "
                        "writes that run's files instead of the real ones")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--targets", type=float, nargs="+", default=None,
                   help="targets to serve; default the dataset's own list, or "
                        "the ladder rungs above the measured floor where it "
                        "has none")
    return p


def main() -> int:
    p = build_parser()
    args = p.parse_args()
    cfg = CONFIGS[args.dataset]
    ladder = [args.prefix + s for s in cfg["ladder"]]
    cross = [args.prefix + s for s in cfg["cross"]]
    out = args.out or RESULTS / (args.prefix + cfg["out"])
    price_floor, price = None, "runtime_calibration.json"
    if "calibration" in cfg:
        price = args.prefix + cfg["calibration"]
        cal = json.loads((RESULTS / price).read_text())
        price_floor = cal["datasets"][cfg["calibration_key"]]["measured_floor"]
    fallback = None
    if "elasticity_fallback" in cfg:
        fallback = json.loads((RESULTS / cfg["elasticity_fallback"]).read_text())[
            "clock_elasticity"]
    m = build(ladder, cross, price_floor, price, fallback,
              normalise=cfg.get("clock_normalise", True))
    if not m["elasticity_pairs"]:
        m["elasticity_carried_from"] = cfg["elasticity_fallback"]
    targets = args.targets or cfg.get("targets")
    if targets is None:
        import ladder_rungs
        if "measured_floor" not in m:
            raise SystemExit("FATAL: no targets given and the ladder carries no "
                             "edgeless run to place the ladder rungs from")
        targets = ladder_rungs.rungs(m["measured_floor"])
    m["targets"] = targets
    print(f"clock elasticity {m['clock_elasticity']:.3f}, " + (
        f"from {len(m['elasticity_pairs'])} graphs timed twice:" if m["elasticity_pairs"]
        else f"carried from {m.get('elasticity_carried_from')}: no graph's two "
             f"timings differ in clock by 2%"))
    for k, ta, tb, ca, cb, x in m["elasticity_pairs"]:
        print(f"   {k}: {ta:.2f} ms at {ca:.0f} MHz vs {tb:.2f} ms at {cb:.0f} MHz -> {x:.3f}")
    if m.get("clock_normalised") is False:
        print(f"  NOT APPLIED: ratios are raw (measured {m['clock_elasticity_measured']:.3f}; "
              f"under the power cap each graph's clock follows its own draw)")
    print(f"anchor {m['anchor_ms']:.2f} ms over {m['anchor_runs']} runs at "
          f"{m['reference_clock_mhz']:.0f} MHz")
    if "anchor_drift" in m:
        print(f"session drift: anchor {100 * m['anchor_drift']:+.2f}% from first to last, "
              f"floor {m['floor_start']:.4f} -> {m['floor_end']:.4f}")
        if (abs(m["anchor_drift"]) > cfg["max_anchor_drift"]
                or abs(m["floor_end"] - m["floor_start"]) > cfg["max_floor_drift"]):
            print(f"FATAL: the session drifted beyond {100 * cfg['max_anchor_drift']:.0f}% on "
                  f"the anchor or {cfg['max_floor_drift']:.2f} on the floor, so its ratios "
                  f"describe no single machine state; nothing written. Re-time the ladder "
                  f"on a warm GPU.")
            return 1
    if "measured_floor" in m:
        print(f"measured floor {m['measured_floor']:.4f} over {m['edgeless_runs']} "
              f"edgeless runs" + (f"; the price's own floor {price_floor:.4f}"
                                  if price_floor is not None else ""))
    print()
    print(f"{'arm':52s} " + " ".join(f"{t:>7}" for t in targets))
    problems = []
    for k, arm in m["arms"].items():
        cells = []
        for t in targets:
            try:
                nom, ext = nominal_for(arm["points"], t)
                cells.append(f"{nom:6.4f}" + ("*" if ext else " "))
            except ValueError as exc:
                cells.append(f"{'--':>7}")
                problems.append(f"{k} at {t}: {exc}")
        print(f"{k:52s} " + " ".join(cells))
    print("(nominal budget to run at, per target; * = extrapolated)\n")
    if problems:
        print("FATAL: this map cannot serve every target; nothing written:\n  "
              + "\n  ".join(problems))
        return 1
    if args.dataset == "ogbn-arxiv":
        validate(m)
    if "measured_floor" in m:
        linearity(m, ladder)
    out.write_text(json.dumps(m, indent=1) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
