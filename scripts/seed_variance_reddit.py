"""How much does the Reddit near-floor result move when the graph is drawn again?

Reads the compression redraws against the recorded draw 0 and prints, per
cell, the mean over training seeds for each draw, the spread of those means
across draws (draw sd) against the training-seed standard error, then the
margins the thesis quotes, once per draw, with how many draws keep the
recorded sign:

  * Ours (local variation + effective resistance, mix 0.5) minus pure
    effective resistance, and minus pure local variation, at 0.52, 0.51 and
    0.505, and minus the better of the two;
  * Ward-4 + effective resistance minus pure effective resistance at 0.5150 and
    0.5125, the rungs bracketing the localised crossing;
  * JC + effective resistance (the sensitivity pair) minus pure effective
    resistance, minus pure JC, and minus the better of the two, at 0.52, 0.51
    and 0.505 (part jc of the job).

Pure local variation draws nothing, so its recorded cell is its only draw and
pairs against every draw of the others; pure JC draws its test vectors, so it
pairs draw by draw. Connectivity per draw follows.

    .venv/bin/python scripts/seed_variance_reddit.py

Runs on Python 3.11.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"

#: label -> (matching or None for mix 0, mix, size cap or None, recorded stems)
ARMS = {
    "Ours": ("loukas", 0.5, None, ["baselines_loukas_3090", "crossing_loukas_3090"]),
    "LV": ("loukas", 1.0, None, ["baselines_loukas_3090", "crossing_loukas_3090"]),
    "ER": (None, 0.0, None, ["crossing_reddit_long_3090", "crossing_reddit_memory_3090"]),
    "Ward4mix": ("ward", 0.5, 4, ["crossing_cap4_3090"]),
    "JC": ("algebraic_jc", 1.0, None, ["baselines_jc_3090"]),
    "JC+ER": ("algebraic_jc", 0.5, None, ["baselines_jc_3090"]),
}
REDRAWN = ["redraw_reddit_loukas_3090", "redraw_reddit_ward4_3090",
           "redraw_reddit_jc_3090"]
BUDGETS = (0.52, 0.5150, 0.5125, 0.51, 0.505)
MARGINS = [("Ours", "ER", (0.52, 0.51, 0.505)), ("Ours", "LV", (0.52, 0.51, 0.505)),
           ("Ward4mix", "ER", (0.5150, 0.5125)),
           ("JC+ER", "ER", (0.52, 0.51, 0.505)), ("JC+ER", "JC", (0.52, 0.51, 0.505))]
#: Mixture, its two pure arms, and whether the coarsener draws nothing (so its
#: recorded draw pairs against every draw).
PAIRS = [("Ours", "ER", "LV", True), ("JC+ER", "ER", "JC", False)]


def rows(stem: str) -> list[dict]:
    out = []
    try:
        with open(RESULTS / ("%s.jsonl" % stem)) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (isinstance(r, dict) and not r.get("error") and "test_deployed" in r
                        and r.get("deletion") == "resistance"
                        and r.get("epochs") == 1500 and r.get("patience") == 100):
                    out.append(r)
    except FileNotFoundError:
        pass
    return out


def arm_of(r: dict) -> str | None:
    for label, (matching, mix, cap, _) in ARMS.items():
        if float(r.get("mix", -1)) != mix:
            continue
        if mix == 0.0:
            return label
        if r.get("matching") != matching:
            continue
        if cap is not None and r.get("size_cap") != cap:
            continue
        return label
    return None


def main() -> int:
    acc: dict[tuple, dict[int, float]] = defaultdict(dict)
    conn: dict[tuple, tuple] = {}
    sources = {stem for _, _, _, stems in ARMS.values() for stem in stems} | set(REDRAWN)
    for stem in sorted(sources):
        for r in rows(stem):
            b = round(float(r["budget_ratio"]), 4)
            if b not in BUDGETS:
                continue
            arm = arm_of(r)
            if arm is None or (stem not in REDRAWN and stem not in ARMS[arm][3]):
                continue
            draw = int(r.get("compression_seed", 0))
            if stem not in REDRAWN and draw != 0:
                continue
            acc[(arm, b, draw)].setdefault(int(r["seed"]), 100.0 * r["test_deployed"])
            conn[(arm, b, draw)] = (r.get("components"), r.get("isolated"),
                                    r.get("largest_fraction"))

    draws = sorted({k[2] for k in acc})
    print("draws present: %s  (0 is the recorded draw)\n" % draws)
    print("%-9s %7s  %s   draw sd   train sem"
          % ("arm", "budget", "  ".join("d%-5d" % d for d in draws)))
    for label in ARMS:
        for b in BUDGETS:
            if not any((label, b, d) in acc for d in draws):
                continue
            means, cells, sems = [], [], []
            for d in draws:
                v = acc.get((label, b, d))
                if v:
                    means.append(statistics.mean(v.values()))
                    cells.append("%6.2f" % means[-1])
                    if len(v) > 1:
                        sems.append(statistics.stdev(v.values()) / len(v) ** 0.5)
                else:
                    cells.append("   -  ")
            sd = statistics.stdev(means) if len(means) > 1 else float("nan")
            sem = statistics.mean(sems) if sems else float("nan")
            print("%-9s %7.4f  %s   %7.3f   %9.3f" % (label, b, "  ".join(cells), sd, sem))

    print("\nmargins per draw, paired over training seeds (LV uses its one draw):")
    for a, c, budgets in MARGINS:
        for b in budgets:
            per_draw = []
            for d in draws:
                va = acc.get((a, b, d))
                vc = acc.get((c, b, 0 if c == "LV" else d))
                if not va or not vc:
                    continue
                common = sorted(set(va) & set(vc))
                if common:
                    per_draw.append((d, statistics.mean(va[s] - vc[s] for s in common)))
            if not per_draw:
                continue
            vals = [m for _, m in per_draw]
            recorded = dict(per_draw).get(0)
            keep = sum(1 for m in vals if recorded is not None and m * recorded > 0)
            print("  %s - %s at %.4f: %s   mean %+.2f%s%s"
                  % (a, c, b, ", ".join("d%d %+.2f" % (d, m) for d, m in per_draw),
                     statistics.mean(vals),
                     (" sd %.2f" % statistics.stdev(vals)) if len(vals) > 1 else "",
                     ("   recorded sign kept by %d/%d" % (keep, len(vals)))
                     if recorded is not None else ""))

    for mixture, deletion, coarsener, fixed in PAIRS:
        print("\n%s minus the better of its pure arms, per draw:" % mixture)
        for b in (0.52, 0.51, 0.505):
            per_draw = []
            for d in draws:
                o, e = acc.get((mixture, b, d)), acc.get((deletion, b, d))
                c = acc.get((coarsener, b, 0 if fixed else d))
                if not (o and e and c):
                    continue
                common = sorted(set(o) & set(e) & set(c))
                if common:
                    better = max(statistics.mean(e[s] for s in common),
                                 statistics.mean(c[s] for s in common))
                    per_draw.append((d, statistics.mean(o[s] for s in common) - better))
            if per_draw:
                vals = [m for _, m in per_draw]
                print("  %.4f: %s   min %+.2f"
                      % (b, ", ".join("d%d %+.2f" % x for x in per_draw), min(vals)))

    print("\nconnectivity per draw (components / isolated / largest component share):")
    for label in ("ER", "Ours", "Ward4mix", "JC+ER"):
        for b in BUDGETS:
            got = [(d, conn[(label, b, d)]) for d in draws if (label, b, d) in conn]
            if got:
                print("  %-9s %.4f  %s" % (label, b, "  ".join(
                    "d%d %s/%s/%.3f" % (d, c[0], c[1], c[2] or 0) for d, c in got)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
