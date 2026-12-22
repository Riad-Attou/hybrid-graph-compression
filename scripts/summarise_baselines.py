"""Summarise an external-baselines sweep, including one still running.

Reads journals rather than the summary JSON, so it works on a sweep in flight:
the journal is fsynced per run while `--out` is only rewritten per
configuration. That matters more than it sounds. A baseline sweep is 25 to 40
GPU-hours on the RTX 4060 Laptop GPU, and the point of being able to read it at
hour three is to find out at hour three -- not at hour forty -- that an arm is
unreached, that a solve did not converge, or that the arms are truncating
unequally against the epoch cap.

    python scripts/summarise_baselines.py results/baselines_reddit_memory.jsonl
    python scripts/summarise_baselines.py results/*.jsonl --reference ward

Every cell is reported with the diagnostics that decide whether it is ADMISSIBLE
before the ones that say who won, because a cell that missed its budget or ran
against a badly converged sparsifier is not a result at all.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

#: What identifies a cell, i.e. everything but the seed.
CELL = ("dataset", "arch", "depth", "budget_ratio", "matching", "deletion",
        "reweight", "mix")

#: The earliest journals carry no ``deletion`` or ``reweight`` field, because
#: neither was a sweep dimension yet. They were all run at these
#: values, which is exactly why ``gnn.run_key`` omits them from a key when they
#: hold them. Anything reading old and new journals together must fill them in
#: the same way -- otherwise the recorded ward runs group under ``None`` and
#: silently fail to pair with the baseline arms they exist to be compared
#: against, which looks like missing data rather than a bug.
FIELD_DEFAULTS = {"deletion": "redundancy", "reweight": "none"}


def normalise(row: dict) -> dict:
    return {**FIELD_DEFAULTS, **row}


def load(paths: list[Path]) -> list[dict]:
    """Every row of every journal, torn final lines skipped."""
    rows: list[dict] = []
    for path in paths:
        if not path.exists():
            raise SystemExit(f"FATAL: missing {path}")
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(normalise(json.loads(line)))
            except json.JSONDecodeError:
                continue                    # a torn final line from a hard kill
    return rows


def paired_t(a: dict[int, float], b: dict[int, float]) -> tuple[float, float, int]:
    """Paired mean difference and its t statistic over the SHARED seeds.

    Paired, not two-sample: every arm in this study is run on the same ten
    seeds precisely so the seed variance can be differenced out, and treating
    them as independent samples throws that away and understates every effect.
    Returns ``(mean difference, t, n)``; ``t`` is nan below two shared seeds.
    """
    shared = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in shared]
    if not diffs:
        return float("nan"), float("nan"), 0
    mean = statistics.mean(diffs)
    if len(diffs) < 2:
        return mean, float("nan"), len(diffs)
    sd = statistics.stdev(diffs)
    # Zero spread: identical arms give t = 0, not infinity; a constant nonzero
    # difference is a genuinely unbounded t.
    t = (mean / (sd / math.sqrt(len(diffs))) if sd > 0
         else (0.0 if mean == 0 else math.copysign(float("inf"), mean)))
    return mean, t, len(diffs)


def arm_name(cell: dict) -> str:
    """A short label for the arm, in the vocabulary the thesis uses.

    At mix 0 the matching is recorded but was never consulted, so it is shown
    after a ``~`` rather than dropped. Dropping it made two rows of an older
    journal -- which swept both matchings at mix 0 before the sweep learned to
    skip the duplicate -- print as two identical lines with different numbers,
    which reads as nondeterminism rather than as what it is.
    """
    mix = cell["mix"]
    if mix == 0.0:
        return f"delete:{cell['deletion']} ~{cell['matching']}"
    if mix == 1.0:
        return f"contract:{cell['matching']}"
    return f"mix{mix:g}:{cell['matching']}+{cell['deletion']}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("journals", nargs="+", type=Path)
    p.add_argument("--reference", default="ward",
                   help="matching whose arm each cell is compared against at "
                        "the same budget and mix; the study's own arm by "
                        "default, so the sign of every reported difference is "
                        "'baseline minus ours'")
    p.add_argument("--epochs", type=int, default=500,
                   help="the sweep's epoch cap, for the truncation check")
    args = p.parse_args()

    rows = load(args.journals)
    # `<journal>.dryrun.jsonl` sits next to the real journal and is easy to
    # pass by mistake or by glob. Its rows have no seed and no accuracy, so
    # they would fail deep inside the comparison with a bare KeyError; say so
    # here instead.
    dry = [r for r in rows if r.get("dry_run")]
    rows = [r for r in rows if not r.get("dry_run")]
    if dry:
        print(f"ignoring {len(dry)} dry-run rows (no seed, nothing trained)\n")
    ok = [r for r in rows if not r.get("error")]
    failed = [r for r in rows if r.get("error")]
    if not ok:
        raise SystemExit(
            f"no completed runs in {len(rows)} journal rows"
            + (" -- these look like dry-run records, not a sweep" if dry else ""))

    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in ok:
        cells[tuple(r.get(k) for k in CELL)].append(r)

    print(f"{len(ok)} completed runs, {len(failed)} failed, "
          f"{len(cells)} configurations\n")

    # ── admissibility first ──────────────────────────────────────────────
    unreached = sorted({k for k, v in cells.items()
                        if not all(r.get("reached", True) for r in v)})
    if unreached:
        print(f"UNREACHED -- below the minimum reachable budget, exclude from any "
              f"matched comparison ({len(unreached)}):")
        for k in unreached:
            c = dict(zip(CELL, k))
            print(f"  b={c['budget_ratio']} {arm_name(c)}")
        print()

    drift = [(k, max(abs(r["achieved_ratio"] - r["budget_ratio"]) for r in v))
             for k, v in cells.items()]
    worst = max(drift, key=lambda kv: kv[1])
    print(f"budget binding: worst |achieved - target| = {worst[1]:.4f} "
          f"at {arm_name(dict(zip(CELL, worst[0])))} "
          f"b={dict(zip(CELL, worst[0]))['budget_ratio']}"
          + ("   OK" if worst[1] <= 0.10 else "   OVER epsilon = 0.10"))

    foster = [r["deletion_foster_ratio"] for r in ok
              if "deletion_foster_ratio" in r]
    if foster:
        off = max(abs(f - 1.0) for f in foster)
        print(f"resistance solve: {len(foster)} runs, worst Foster deviation "
              f"{off:.2e}" + ("   OK" if off < 0.01 else
                              "   SUSPECT, raise --resistance-iters"))

    resid = [max(r["loukas_level_residuals"]) for r in ok
             if r.get("loukas_level_residuals")]
    if resid:
        print(f"loukas eigensolve: worst level residual {max(resid):.2e}"
              + ("   OK" if max(resid) < 1e-3 else "   SUSPECT"))

    capped = [r for r in ok if r.get("epochs_run", 0) >= args.epochs]
    if capped:
        by_arm: dict[str, int] = defaultdict(int)
        for r in capped:
            by_arm[arm_name(r)] += 1
        print(f"epoch cap: {len(capped)} of {len(ok)} runs hit {args.epochs} "
              "epochs -- unequal truncation biases the comparison")
        for name, n in sorted(by_arm.items(), key=lambda kv: -kv[1]):
            print(f"    {name:>28}: {n}")
    print()

    # ── then the comparison ──────────────────────────────────────────────
    by_seed = {k: {r["seed"]: r["test_deployed"] for r in v}
               for k, v in cells.items()}

    header = (f"{'budget':>7} {'arm':>28} {'deployed':>16} "
              f"{'vs ' + args.reference:>18} {'ceilTr':>8} {'cmax':>7} "
              f"{'comps':>8} {'sup':>6}"
              "\n(* = test-split ceiling, from a journal predating "
              "ceiling_train; not a prospective quantity. comps = connected "
              "components,\n sup = share of supernodes carrying any training "
              "label. A sparsifier that fragments the graph is not a strong\n "
              "sparsifier, and an arm that lost its supervision did not lose "
              "on fidelity.)")
    for dataset in sorted({r["dataset"] for r in ok}):
        print(f"=== {dataset} ===")
        print(header)
        keys = [k for k in cells if dict(zip(CELL, k))["dataset"] == dataset]
        for k in sorted(keys, key=lambda k: (-dict(zip(CELL, k))["budget_ratio"],
                                             dict(zip(CELL, k))["mix"])):
            c = dict(zip(CELL, k))
            acc = [r["test_deployed"] for r in cells[k]]
            ref_key = tuple(args.reference if f == "matching" else c[f]
                            for f in CELL)
            cell = f"{statistics.mean(acc):.4f}+-{statistics.pstdev(acc):.4f}"
            if ref_key in by_seed and ref_key != k:
                mean, t, n = paired_t(by_seed[k], by_seed[ref_key])
                delta = f"{mean * 100:+.2f}pt t={t:+.1f}" if n > 1 else "  -"
            else:
                delta = "  (reference)" if ref_key == k else "  -"
            # ceiling_train is the prospective quantity and the one to quote;
            # the earliest journals only carry the test-split ceiling, so
            # fall back to it and SAY which one is shown rather
            # than printing a bare number that means different things per row.
            head = cells[k][0]
            ceil = head.get("ceiling_train", head.get("ceiling_test"))
            mark = "" if "ceiling_train" in head else "*"
            cmax = head.get("cluster_max")
            comps = head.get("components")
            sup = head.get("supervised_share")
            print(f"{c['budget_ratio']:>7.2f} {arm_name(c):>28} {cell:>16} "
                  f"{delta:>18} "
                  f"{('-' if ceil is None else f'{ceil:.4f}{mark}'):>8} "
                  f"{('-' if cmax is None else str(cmax)):>7} "
                  f"{('-' if comps is None else str(comps)):>8} "
                  f"{('-' if sup is None else f'{sup:.3f}'):>6}")
        print()

    if failed:
        print(f"failures ({len(failed)}):")
        seen: dict[str, int] = defaultdict(int)
        for r in failed:
            seen[str(r.get("error"))[:80]] += 1
        for msg, n in sorted(seen.items(), key=lambda kv: -kv[1]):
            print(f"  {n:>4}x {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
