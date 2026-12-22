"""The budget map's clock audit: was the ogbn-arxiv clock correction correcting time, or graphs?

    python scripts/clock_audit.py

Read-only over recorded journals; no GPU. The per-arm budget map
(scripts/budget_map.py) and the out-of-sample audit of the ogbn-arxiv
comparison block scaled every step to the anchor's SM clock with an elasticity
of 0.209, estimated from graphs timed in two sessions. The intent was to remove
the cold-start drift of a session's first minutes. Flickr's map shows that
under the RTX 4060 Laptop GPU's 55 W power cap each graph's clock is set by its
own workload, so the same correction biases graphs against each other. This
script asks whether that happened on ogbn-arxiv, and prints:

1. the clock of every comparison-block cell beside its position in the session,
   temperature and power,
   and the within-graph elasticity (the same graph timed across ten seeds at
   different clocks) -- if clock moved step time inside a steady session, it
   would show here;
2. each arm's achieved ratio against its target, raw and clock-normalised, and
   the spread between arms per rung, for the block and for DSpar's session;
3. a first-order estimate of what the raw reading does to the table: each arm's
   mean accuracy moved to its target along its own measured curve, and the
   comparisons the text rests on (the two committed predictions, the
   operator choice, Ward against the random-matching control);
4. how far the map itself would move each arm's nominal budget if built raw.

The first-order estimate is linear interpolation between adjacent rungs, not a
re-run, and is labelled that way wherever it is quoted.
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_map as bm  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
ELASTICITY = 0.209
SESSION = ["comparison_arxiv_deletion", "comparison_arxiv_ward", "comparison_arxiv_external"]
TARGETS = [0.95, 0.90, 0.85, 0.80, 0.76]
METRIC = "test_deployed"


def load(stem: str) -> list[dict]:
    out = []
    for line in open(RESULTS / f"{stem}.jsonl"):
        if line.strip():
            r = json.loads(line)
            if not r.get("error") and r.get("step_ms"):
                out.append(r)
    return out


def con(r: dict, k: str) -> float:
    return r["contention"][k]


def clock(r: dict) -> float:
    return con(r, "sm_clock_mhz_median")


def arm(r: dict) -> str:
    if r["mix"] == 0:
        return f"{r['deletion']} deletion"
    return f"{r['matching']} mu={r['mix']:g}"


def ratios(rows: list[dict]) -> dict[tuple, tuple[float, float, list[dict]]]:
    """(arm, target) -> (raw, clock-normalised, rows), against the rows' anchor."""
    anchor = [r for r in rows if r["budget_ratio"] == 1.0]
    c0 = st.median(clock(r) for r in anchor)
    t_raw = st.median(r["step_ms"] for r in anchor)
    t_nor = st.median(r["step_ms"] * (clock(r) / c0) ** ELASTICITY for r in anchor)
    cells: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["budget_ratio"] not in (1.0, None):
            cells.setdefault((arm(r), r["budget_ratio"]), []).append(r)
    return {k: (st.median(r["step_ms"] for r in v) / t_raw,
                st.median(r["step_ms"] * (clock(r) / c0) ** ELASTICITY for r in v) / t_nor, v)
            for k, v in cells.items()}


def within_graph_elasticity(cells: dict) -> dict[str, float]:
    """Pooled slope of -log(step) on log(clock) over identical graphs."""
    acc: dict[str, list[tuple[float, float]]] = {}
    for (a, _), (_, _, rows) in cells.items():
        groups: dict[tuple, list[dict]] = {}
        for r in rows:
            groups.setdefault((r["n_nodes"], r["n_edges"]), []).append(r)
        for g in groups.values():
            if len(g) < 3:
                continue
            xs = [math.log(clock(r)) for r in g]
            ys = [math.log(r["step_ms"]) for r in g]
            mx, my = st.mean(xs), st.mean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            if sxx > 1e-6:
                acc.setdefault(a, []).append(
                    (-sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx, sxx))
    return {a: sum(e * s for e, s in v) / sum(s for _, s in v) for a, v in acc.items()}


def main() -> int:
    session = [r for s in SESSION for r in load(s)]
    cells = ratios(session)
    anchor = [r for r in session if r["budget_ratio"] == 1.0]
    pos = {id(r): i for i, r in enumerate(session)}
    print(f"ogbn-arxiv comparison block, one session: {len(session)} runs; anchor at positions "
          f"{pos[id(anchor[0])]}-{pos[id(anchor[-1])]}, {st.median(clock(r) for r in anchor):.0f} MHz, "
          f"{st.median(r['step_ms'] for r in anchor):.2f} ms")

    print("\n1. clock by cell, in session order (temperature and power alongside)")
    for (a, b), (_, _, rows) in sorted(cells.items(), key=lambda kv: pos[id(kv[1][2][0])]):
        print(f"   {pos[id(rows[0])]:3d}  {b:.2f} {a:24s} {st.median(clock(r) for r in rows):6.0f} MHz  "
              f"{st.median(con(r, 'temperature_c_median') for r in rows):3.0f} C  "
              f"{st.median(con(r, 'power_w_median') for r in rows):4.1f} W  "
              f"{rows[0]['n_edges'] / rows[0]['n_nodes']:.2f} edges/node")
    print("   within-graph elasticity (same graph, ten seeds, different clocks):")
    for a, e in sorted(within_graph_elasticity(cells).items()):
        print(f"      {a:24s} {e:+.3f}")

    print("\n2. achieved minus target, budget points: raw | clock-normalised")
    for b in TARGETS:
        here = sorted((a, raw, nor) for (a, bb), (raw, nor, _) in cells.items() if bb == b)
        for a, raw, nor in here:
            print(f"   {b:.2f} {a:24s} {100 * (raw - b):+6.2f} | {100 * (nor - b):+6.2f}")
        raws, nors = [x[1] for x in here], [x[2] for x in here]
        print(f"   {b:.2f} worst arm {100 * max(abs(x - b) for x in raws):.2f} | "
              f"{100 * max(abs(x - b) for x in nors):.2f}; between arms "
              f"{100 * (max(raws) - min(raws)):.2f} | {100 * (max(nors) - min(nors)):.2f}")
    dspar = ratios(load("comparison_arxiv_dspar"))
    print("   DSpar, own session and anchor: " + ", ".join(
        f"{b:.2f} {100 * (raw - b):+.2f} | {100 * (nor - b):+.2f}"
        for (_, b), (raw, nor, _) in sorted(dspar.items(), key=lambda kv: -kv[0][1])))

    print("\n3. first-order: each arm's mean accuracy moved to its target along its own "
          "curve (linear between adjacent rungs; an estimate, not a re-run)")
    acc = {k: (100 * st.mean(r[METRIC] for r in rows), raw,
               {r["seed"]: 100 * r[METRIC] for r in rows})
           for k, (raw, _, rows) in cells.items()}
    moved = {}
    for a in sorted({a for a, _ in acc}):
        for i, b in enumerate(TARGETS):
            m, x, _ = acc[(a, b)]
            m2, x2, _ = acc[(a, TARGETS[i - 1 if i else 1])]
            slope = (m2 - m) / (x2 - x) if abs(x2 - x) > 1e-4 else 0.0
            moved[(a, b)] = m + slope * (b - x)
        print(f"   {a:24s} " + "  ".join(f"{acc[(a, b)][0]:5.2f}>{moved[(a, b)]:5.2f}"
                                       for b in TARGETS))

    def paired(a1: str, a2: str, b: float) -> str:
        d = [acc[(a1, b)][2][s] - acc[(a2, b)][2][s] for s in acc[(a1, b)][2]]
        t = st.mean(d) / (st.stdev(d) / math.sqrt(len(d)))
        return f"{st.mean(d):+.2f} (t {t:+.1f}) > {moved[(a1, b)] - moved[(a2, b)]:+.2f}"

    print("   prediction 1, Loukas mu=1 minus mu=0.5:")
    for b in TARGETS:
        print(f"      {b:.2f} {paired('loukas mu=1', 'loukas mu=0.5', b)}")
    print("   prediction 2, best deletion against worst pure contraction (moved):")
    for b in (0.80, 0.76):
        bd = max((a for a, bb in moved if bb == b and a.endswith("deletion")),
                 key=lambda a: moved[(a, b)])
        wc = min((a for a, bb in moved if bb == b and a.endswith("mu=1")),
                 key=lambda a: moved[(a, b)])
        print(f"      {b:.2f} {bd} {moved[(bd, b)]:.2f} against {wc} {moved[(wc, b)]:.2f}")
    print("   operator choice, JC minus Loukas at mu=1:")
    for b in (0.85, 0.80, 0.76):
        print(f"      {b:.2f} {paired('algebraic_jc mu=1', 'loukas mu=1', b)}")
    print("   Ward cap 4 minus random matching at mu=1:")
    for b in TARGETS:
        print(f"      {b:.2f} {paired('ward mu=1', 'random_matching mu=1', b)}")
    print("   rank order at each rung, as run > moved (top three):")
    for b in TARGETS:
        here = [a for a, bb in acc if bb == b]
        top = lambda f: [a for a in sorted(here, key=f)][:3]  # noqa: E731
        print(f"      {b:.2f} {top(lambda a: -acc[(a, b)][0])} > {top(lambda a: -moved[(a, b)])}")

    print("\n4. the map built raw: nominal budget minus the shipped map's, budget points")
    shipped = bm.build(bm.LADDER, bm.CROSS, normalise=True)
    raw = bm.build(bm.LADDER, bm.CROSS, normalise=False)
    for k in sorted(shipped["arms"]):
        cells_ = []
        for t in TARGETS:
            try:
                n1, _ = bm.nominal_for(shipped["arms"][k]["points"], t)
                n2, ext = bm.nominal_for(raw["arms"][k]["points"], t)
                cells_.append(f"{100 * (n2 - n1):+5.2f}{'*' if ext else ' '}")
            except ValueError:
                cells_.append("   -- ")
        print(f"   {k.split('|', 3)[3]:46s} " + " ".join(cells_))
    print("   (* extrapolated below the ladder's lowest rung)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
