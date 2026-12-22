"""Ceiling slack per contraction operator: how far below its label ceiling each lands.

The two-branch model's ceiling branch says a ceiling-limited arm lands a
constant slack ``s`` below its training-split ceiling. It was fitted on Ward
arms (``s = 0.0493`` at the shipped cap). This prints, per operator and budget,
``ceiling_train - accuracy`` and the error the Ward-fitted ``s`` makes, so the
question "does the ceiling branch transfer to another operator?" is answered
from the journals rather than assumed.

    python scripts/operator_slack.py

Measured on Reddit's memory budget, RTX 3090, pure contraction: Ward at
cap 4 sits 4.94 points below its ceiling (4.78-5.35), Loukas 3.65 (3.47-4.30).
The FORM transfers -- both are flat near the floor -- but the CONSTANT is per
operator, and the Ward-fitted slack under-predicts Loukas by 0.6-1.5 points.

Add an arm by adding a line to ``ARMS``; a dry-run journal works too for the
ceiling column, which is what a prospective prediction needs.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"

#: Ward-fitted ceiling-branch slack, shipped cap (the two-branch fit).
WARD_SLACK = 0.0493

#: (label, journal stems, row filter). Pure contraction only: mix 1.0.
ARMS = [
    ("Ward cap 4", ["cap4_reddit_memory_3090", "crossing_cap4_3090"],
     {"matching": "ward", "mix": 1.0, "size_cap": 4}),
    ("Loukas", ["baselines_loukas_3090", "crossing_loukas_3090"],
     {"matching": "loukas", "mix": 1.0}),
    # Committed as a prediction before any JC accuracy existed.
    ("algebraic JC", ["baselines_jc_3090", "crossing_jc_3090"],
     {"matching": "algebraic_jc", "mix": 1.0}),
]


def cells(stems, where):
    out: dict[float, list[dict]] = {}
    for stem in stems:
        path = RESULTS / f"{stem}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("error") or r.get("test_deployed") is None:
                continue
            if any(r.get(k) != v for k, v in where.items()):
                continue
            out.setdefault(round(r["budget_ratio"], 4), []).append(r)
    return out


def main() -> int:
    for label, stems, where in ARMS:
        data = cells(stems, where)
        if not data:
            print(f"{label}: no rows")
            continue
        print(f"{label}  (ceiling_train, accuracy, slack, error of the Ward-fitted slack)")
        slacks = []
        for b in sorted(data, reverse=True):
            c = 100 * statistics.mean(r["ceiling_train"] for r in data[b])
            a = 100 * statistics.mean(r["test_deployed"] for r in data[b])
            slacks.append(c - a)
            print(f"  {b:<7} {c:6.2f} {a:6.2f} {c - a:5.2f} {a - (c - 100 * WARD_SLACK):+6.2f}")
        print(f"  slack mean {statistics.mean(slacks):.2f}, range "
              f"{min(slacks):.2f}-{max(slacks):.2f} points over {len(slacks)} rungs\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
