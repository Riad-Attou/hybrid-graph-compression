"""Guards and the pre-training gate for the Reddit compression redraws.

The redraw driver calls this twice over:

    python scripts/redraw_gate.py count JOURNAL CS "BUDGETS" "MIXES"
        Successful runs of compression seed CS in JOURNAL, restricted to the
        given budgets and mixes: one per (budget, mix, training seed), so a
        relaunch can tell how much of a draw is done. Error rows never count.

    python scripts/redraw_gate.py check [--strict] DRYRUN_JOURNAL...
        Reads dry-run rows and checks, per cell (arm, budget):
          * every row reached its budget without an error;
          * draw 0 rebuilds the RECORDED graph: node and edge counts,
            components, isolated nodes, largest component and training ceiling
            equal to the recorded row's (so the new draws pair with draw 0);
          * every other draw is a different graph (its edge fingerprint differs
            from draw 0's) with the same edge count where the design fixes it
            (FIXED_EDGES);
          * Ours (local variation + effective resistance) keeps an identical
            partition across draws, because local variation draws nothing;
          * Ward at cap 4 holds the cap.
        With --strict a failed check exits 1 (the gate on the RTX 3090);
        without it the report is printed and the exit status is 0 (the
        pre-flight on the RTX 4060, where a different GPU may legitimately
        rebuild draw 0 a few edges apart).

Runs on Python 3.11.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"

#: Recorded draw-0 journals per arm, searched in order. Arm keys are
#: (matching or "ER" for pure deletion, mix).
RECORDED = {
    ("loukas", 0.5): ["baselines_loukas_3090", "crossing_loukas_3090"],
    ("ER", 0.0): ["crossing_reddit_long_3090", "crossing_reddit_memory_3090"],
    ("ward", 0.5): ["crossing_cap4_3090"],
    ("algebraic_jc", 1.0): ["baselines_jc_3090"],
    ("algebraic_jc", 0.5): ["baselines_jc_3090"],
}
LABEL = {("loukas", 0.5): "Ours (LV+ER)", ("ER", 0.0): "pure ER",
         ("ward", 0.5): "Ward-4+ER", ("algebraic_jc", 1.0): "pure JC",
         ("algebraic_jc", 0.5): "JC+ER"}
#: Arms whose redraws must keep draw 0's edge count: the fixed-size sampler on
#: the uncompressed graph, and Ours, whose deterministic contraction leaves the
#: sampler the same graph in every draw. A random contraction (Ward, JC) moves
#: the count with the partition.
FIXED_EDGES = {("ER", 0.0), ("loukas", 0.5)}
STRUCTURE = ("n_nodes", "n_edges", "components", "isolated")


def _rows(path: Path) -> list[dict]:
    out = []
    try:
        with open(path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(r, dict):
                    out.append(r)
    except FileNotFoundError:
        pass
    return out


def arm_of(r: dict) -> tuple:
    mix = float(r.get("mix", -1))
    return ("ER", 0.0) if mix == 0.0 else (r.get("matching"), mix)


def count(journal: str, cs: str, budgets: str, mixes: str) -> int:
    want_b = {round(float(b), 4) for b in budgets.split()}
    want_m = {float(m) for m in mixes.split()}
    seen = set()
    for r in _rows(Path(journal)):
        if r.get("error") or "test_deployed" not in r:
            continue
        if int(r.get("compression_seed", 0)) != int(cs):
            continue
        b = round(float(r.get("budget_ratio", -1)), 4)
        m = float(r.get("mix", -1))
        if b in want_b and m in want_m:
            seen.add((b, m, r.get("matching"), r.get("deletion"), r.get("seed")))
    return len(seen)


def recorded_row(arm: tuple, budget: float) -> dict | None:
    for stem in RECORDED.get(arm, []):
        for r in _rows(RESULTS / f"{stem}.jsonl"):
            if r.get("error") or "test_deployed" not in r:
                continue
            if arm_of(r) != arm or r.get("deletion") != "resistance":
                continue
            if round(float(r["budget_ratio"]), 4) == budget:
                return r
    return None


def check(paths: list[str], strict: bool) -> int:
    cells: dict[tuple, dict[int, dict]] = defaultdict(dict)
    problems: list[str] = []
    for p in paths:
        for r in _rows(Path(p)):
            arm = arm_of(r)
            b = round(float(r.get("budget_ratio", -1)), 4)
            draw = int(r.get("compression_seed", 0))
            if r.get("error") or not r.get("reached"):
                problems.append("%s b=%.4f draw %d: reached=%s error=%s"
                                % (LABEL.get(arm, arm), b, draw, r.get("reached"), r.get("error")))
                continue
            cells[(arm, b)][draw] = r
    if not cells:
        problems.append("no dry-run rows in " + ", ".join(paths))

    for (arm, b) in sorted(cells, key=lambda k: (str(k[0]), k[1])):
        draws = cells[(arm, b)]
        name = "%s b=%.4f" % (LABEL.get(arm, arm), b)
        line = [name]
        base = draws.get(0)
        if base is not None:
            rec = recorded_row(arm, b)
            if rec is None:
                problems.append(name + ": no recorded draw-0 row to compare with")
            else:
                diffs = [k for k in STRUCTURE if rec.get(k) != base.get(k)]
                if abs(float(rec["largest_fraction"]) - float(base["largest_fraction"])) > 1e-12:
                    diffs.append("largest_fraction")
                if abs(float(rec["ceiling_train"]) - float(base["ceiling_train"])) > 1e-9:
                    diffs.append("ceiling_train")
                if diffs:
                    problems.append("%s: draw 0 does not rebuild the recorded graph (%s): %s"
                                    % (name, ", ".join(diffs),
                                       "; ".join("%s %s vs recorded %s" % (k, base.get(k), rec.get(k))
                                                 for k in diffs)))
                    line.append("draw0 DIFFERS")
                else:
                    line.append("draw0 = recorded")
        for d in sorted(draws):
            r = draws[d]
            line.append("d%d |V|=%s |E|=%s comp=%s iso=%s ceilTr=%.5f cmax=%s"
                        % (d, r.get("n_nodes"), r.get("n_edges"), r.get("components"),
                           r.get("isolated"), float(r.get("ceiling_train") or 0),
                           r.get("cluster_max")))
            if arm == ("ward", 0.5) and (r.get("cluster_max") or 0) > 4:
                problems.append("%s draw %d: cluster_max %s above the cap" % (name, d, r.get("cluster_max")))
            if d == 0 or base is None:
                continue
            if not r.get("edge_fingerprint") or not base.get("edge_fingerprint"):
                problems.append("%s draw %d: no edge_fingerprint to compare" % (name, d))
            elif r["edge_fingerprint"] == base["edge_fingerprint"]:
                problems.append("%s draw %d: SAME graph as draw 0; the seed did not reach the sampler"
                                % (name, d))
            if arm in FIXED_EDGES and r.get("n_edges") != base.get("n_edges"):
                problems.append("%s draw %d: edge count %s, draw 0 has %s"
                                % (name, d, r.get("n_edges"), base.get("n_edges")))
            if arm == ("loukas", 0.5):
                for k in ("n_nodes", "ceiling_train", "num_contractions"):
                    if r.get(k) != base.get(k):
                        problems.append("%s draw %d: %s %s differs from draw 0's %s, but local "
                                        "variation draws nothing" % (name, d, k, r.get(k), base.get(k)))
        print("\n    ".join(line))

    print()
    if problems:
        print("GATE %s: %d problem(s)" % ("FAILED" if strict else "REPORT", len(problems)))
        for p in problems:
            print("  - " + p)
        return 1 if strict else 0
    print("GATE PASSED: %d cells, every draw reached its budget, draw 0 rebuilds the "
          "recorded graphs, every other draw is a different graph" % len(cells))
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 5 and argv[0] == "count":
        print(count(*argv[1:5]))
        return 0
    if argv and argv[0] == "check":
        strict = "--strict" in argv
        paths = [a for a in argv[1:] if a != "--strict"]
        return check(paths, strict)
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
