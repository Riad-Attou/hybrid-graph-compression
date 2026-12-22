"""How much does a margin move when the compressed graph is drawn again?

Reads the compression-seed check: the ogbn-arxiv comparison block's tie and
small-margin cells re-drawn at compression seeds 1-4, with the recorded
comparison journals as draw 0.

Every recorded cell built its graph once and its ten seeds vary training only,
so a paired t statistic measures training randomness on ONE draw. This prints,
per cell, the mean over training seeds for each draw, the spread of those means
across draws (draw sd) against the training-seed standard error, and then the
margins the thesis quotes -- Ward cap 4 minus the random matching, JC minus
Loukas, DSpar and random deletion minus effective resistance -- once per draw,
with how many of the five draws keep the recorded sign.

    .venv/bin/python scripts/seed_variance.py

Loukas draws nothing (gnn.compression_generators), so its recorded cell is its
only draw and pairs against every JC draw.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
RECORDED = ["comparison_arxiv_ward", "comparison_arxiv_external",
            "comparison_arxiv_deletion", "comparison_arxiv_dspar"]
REDRAWN = ["seeds_arxiv_ward", "seeds_arxiv_external", "seeds_arxiv_deletion"]
BUDGETS = (0.8, 0.76)

#: (label, matching or None for mix 0, mix, deletion)
ARMS = [
    ("Ward-4", "ward", 1.0, "resistance"),
    ("RandMatch", "random_matching", 1.0, "resistance"),
    ("JC", "algebraic_jc", 1.0, "resistance"),
    ("Loukas", "loukas", 1.0, "resistance"),
    ("ER", None, 0.0, "resistance"),
    ("DSpar", None, 0.0, "dspar"),
    ("Random", None, 0.0, "random"),
]
MARGINS = [("Ward-4", "RandMatch"), ("JC", "Loukas"),
           ("DSpar", "ER"), ("Random", "ER")]


def rows(stem: str) -> list[dict]:
    out = []
    try:
        for line in open(RESULTS / f"{stem}.jsonl"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and not r.get("error") and "test_deployed" in r:
                out.append(r)
    except FileNotFoundError:
        pass
    return out


def arm_of(r: dict) -> str | None:
    for label, matching, mix, deletion in ARMS:
        if r.get("mix") != mix or r.get("deletion") != deletion:
            continue
        if mix == 0.0 or r.get("matching") == matching:
            return label
    return None


def main() -> int:
    # acc[(arm, budget, draw)][training seed] = accuracy in points
    acc: dict[tuple, dict[int, float]] = defaultdict(dict)
    for stem in RECORDED + REDRAWN:
        for r in rows(stem):
            if r.get("budget_ratio") not in BUDGETS:
                continue
            arm = arm_of(r)
            if arm is None:
                continue
            draw = int(r.get("compression_seed", 0))
            acc[(arm, r["budget_ratio"], draw)][r["seed"]] = 100.0 * r["test_deployed"]

    draws = sorted({k[2] for k in acc})
    print(f"draws present: {draws}  (0 is the recorded draw)\n")
    print(f"{'arm':10} {'budget':>6}  " + "  ".join(f"d{d:<5}" for d in draws)
          + "   draw sd   train sem")
    for label, *_ in ARMS:
        for b in BUDGETS:
            means = []
            cells = []
            for d in draws:
                v = acc.get((label, b, d))
                if v:
                    means.append(statistics.mean(v.values()))
                    cells.append(f"{means[-1]:6.2f}")
                else:
                    cells.append("   -  ")
            sems = [statistics.stdev(v.values()) / len(v) ** 0.5
                    for (a, bb, d), v in acc.items() if a == label and bb == b and len(v) > 1]
            sd = statistics.stdev(means) if len(means) > 1 else float("nan")
            sem = statistics.mean(sems) if sems else float("nan")
            print(f"{label:10} {b:6.2f}  " + "  ".join(cells)
                  + f"   {sd:7.3f}   {sem:9.3f}")

    print("\nmargins per draw, paired over training seeds (Loukas uses its one draw):")
    for a, c in MARGINS:
        for b in BUDGETS:
            per_draw = []
            for d in draws:
                va = acc.get((a, b, d))
                vc = acc.get((c, b, d)) or acc.get((c, b, 0)) if c == "Loukas" else acc.get((c, b, d))
                if not va or not vc:
                    continue
                common = sorted(set(va) & set(vc))
                if not common:
                    continue
                per_draw.append((d, statistics.mean(va[s] - vc[s] for s in common)))
            if not per_draw:
                continue
            vals = [m for _, m in per_draw]
            recorded = dict(per_draw).get(0)
            keep = (sum(1 for m in vals if recorded is not None and m * recorded > 0)
                    if recorded else None)
            print(f"  {a} - {c} at {b:.2f}: "
                  + ", ".join(f"d{d} {m:+.2f}" for d, m in per_draw)
                  + f"   mean {statistics.mean(vals):+.2f}"
                  + (f" sd {statistics.stdev(vals):.2f}" if len(vals) > 1 else "")
                  + (f"   recorded sign kept by {keep}/{len(vals)}" if keep is not None else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
