"""Compression time against the training time it saves, end to end.

The budget matches a training step's measured cost, but arms stop at different
epochs and compression is not free. For Ours on the four graphs with a measured
budget, at the loosest and tightest budget points, this reads from the journals

* ``compress_seconds``, timed once per configuration;
* the training time, ``epochs_run * step_ms``: the timed training steps up to
  early stopping, without the per-epoch validation pass;

and the uncompressed graph's training time beside it, then reports how many
training runs on the compressed graph repay one compression. Medians over the
ten seeds.

    python scripts/end_to_end_cost.py            # markdown, every arm
    python scripts/end_to_end_cost.py --latex    # Ours only, the thesis rows

Reddit ran on a shared RTX 3090 whose other jobs this does not control, the
anchor in another session; the others on the RTX 4060, ogbn-arxiv's anchor in
its block's own session.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = Path(__file__).resolve().parents[1] / "results"
LADDER_GROUPS = ("del_random", "del_res", "randmatch", "ward4", "external")


def _rows(stem: str) -> list[dict]:
    out = []
    for line in (RESULTS / f"{stem}.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r.get("error") and r.get("test_deployed") is not None:
            out.append(r)
    return out


def summary(rows: list[dict]) -> dict:
    """Medians over seeds: compression seconds, epochs, training seconds."""
    return {"seeds": len(rows),
            "compress_s": statistics.median(r.get("compress_seconds") or 0.0 for r in rows),
            "best_epoch": statistics.median(r["best_epoch"] for r in rows),
            "train_s": statistics.median(r["epochs_run"] * r["step_ms"] / 1e3 for r in rows)}


def repay(compress_s: float, anchor_train_s: float, train_s: float) -> float | None:
    """Training runs on the compressed graph that repay one compression;
    ``None`` when a run on it takes no less time than on the original."""
    saving = anchor_train_s - train_s
    return compress_s / saving if saving > 0 else None


def _ladder_arm(r: dict) -> str:
    if r["mix"] == 0.0:
        return "ER" if r["deletion"] == "resistance" else "random deletion"
    name = {"algebraic_jc": "JC", "loukas": "LV", "ward": "Ward-4",
            "random_matching": "random matching"}[r["matching"]]
    return name if r["mix"] == 1.0 else f"{name} + ER"


def load() -> dict[str, dict]:
    """Per graph: the anchor's summary, Ours's arm, and every arm's summary at
    the loosest and tightest budget points."""
    import comparison_table as ct

    out: dict[str, dict] = {}
    for g, arms, budgets, anchor in (
            ("Reddit", ct.ARMS, (0.90, 0.51), _rows("uncompressed_reddit_3090")),
            ("ogbn-arxiv", ct.ARXIV_ARMS, (0.95, 0.76),
             [r for r in _rows("comparison_arxiv_deletion") if r["budget_ratio"] == 1.0])):
        cells = {}
        for name, _, _, stems, where, _ in arms:
            for b in budgets:
                rows = [r for s in stems if (RESULTS / f"{s}.jsonl").exists()
                        for r in _rows(s) if round(r["budget_ratio"], 4) == b
                        and all(r.get(k) == v for k, v in where.items())
                        and r.get("epochs") == 1500]
                if rows:
                    cells[(name, b)] = summary(rows)
        out[g] = {"anchor": summary(anchor), "ours": "Ours", "budgets": budgets,
                  "cells": cells}
    for g, name in (("Reddit2", "reddit2"), ("Flickr", "flickr")):
        rows = [r for grp in LADDER_GROUPS for r in _rows(f"{name}_{grp}")]
        bs = sorted({round(r["budget_ratio"], 6) for r in rows}, reverse=True)
        budgets = (bs[0], bs[-1])
        by: dict[tuple[str, float], list[dict]] = {}
        for r in rows:
            b = round(r["budget_ratio"], 6)
            if b in budgets:
                by.setdefault((_ladder_arm(r), b), []).append(r)
        out[g] = {"anchor": summary(_rows(f"{name}_anchor")), "ours": "JC",
                  "budgets": budgets, "cells": {k: summary(v) for k, v in by.items()}}
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--latex", action="store_true")
    args = p.parse_args()
    data = load()
    if args.latex:
        for g, d in data.items():
            a = d["anchor"]
            for i, b in enumerate(d["budgets"]):
                c = d["cells"][(d["ours"], b)]
                k = repay(c["compress_s"], a["train_s"], c["train_s"])
                lead = g if i == 0 else ""
                print(f"        {lead} & ${b:g}$ & ${c['compress_s']:.1f}$ & "
                      f"${a['train_s']:.1f}$ & ${c['train_s']:.1f}$ & "
                      + ("never" if k is None else f"${k:.1f}$") + r" \\")
        return 0
    for g, d in data.items():
        a = d["anchor"]
        print(f"## {g}: uncompressed {a['train_s']:.1f} s of training "
              f"(best epoch {a['best_epoch']:.0f}); Ours is {d['ours']}")
        print("| arm | budget | compression s | best epoch | training s | runs to repay |")
        print("|---|---|---|---|---|---|")
        for (arm, b), c in sorted(d["cells"].items(), key=lambda kv: (-kv[0][1], kv[0][0])):
            k = repay(c["compress_s"], a["train_s"], c["train_s"])
            print(f"| {arm} | {b:g} | {c['compress_s']:.1f} | {c['best_epoch']:.0f} | "
                  f"{c['train_s']:.1f} | " + ("never" if k is None else f"{k:.1f}") + " |")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
