"""How many training runs the journals record, by architecture and depth.

A run counts if its row has no error, is not a dry run, records a test
accuracy and trained for at least 500 epochs. The cap excludes smoke tests (3
and 100 epochs), memory bootstraps (30) and the short timing runs of the price
ladders and session anchors (300), whose accuracies are never reported. A row
that another journal already holds (same dataset, session, seed, arm, accuracy
and step time) is counted once.

    python scripts/run_count.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
MIN_EPOCHS = 500


def count(results: Path = RESULTS) -> tuple[Counter, int]:
    """Runs by (architecture, depth), and duplicate rows skipped."""
    seen: set[tuple] = set()
    runs: Counter = Counter()
    duplicates = 0
    for path in sorted(results.glob("*.jsonl")):
        if path.name.endswith((".dryrun.jsonl", ".env.jsonl")):
            continue
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("error") or r.get("dry_run") or r.get("test_deployed") is None:
                continue
            if r.get("epochs") is not None and r["epochs"] < MIN_EPOCHS:
                continue
            key = tuple(r.get(k) for k in ("dataset", "session", "seed", "budget_ratio",
                                           "matching", "mix", "deletion", "arch", "depth",
                                           "test_deployed", "step_ms"))
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            runs[(r.get("arch"), r.get("depth"))] += 1
    return runs, duplicates


def main() -> int:
    runs, duplicates = count()
    for (arch, depth), n in sorted(runs.items(), key=lambda kv: -kv[1]):
        print(f"{arch} depth {depth}: {n}")
    print(f"total: {sum(runs.values())}  (duplicate rows skipped: {duplicates})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
