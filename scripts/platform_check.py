"""Decide whether wall-clock time is trustworthy on THIS machine.

Run this before any calibration. The thesis fixes measured wall-clock time as
the primary budget, and that decision is only defensible if the machine
produces stable timings. A laptop GPU throttles; a shared notebook runtime is
contended. Either can silently invalidate every matched-budget comparison.

The drift figure this prints belongs in the thesis as the empirical
justification for the primary-budget choice.

    python scripts/platform_check.py --device cuda --minutes 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hgc import contention, env, profiling  # noqa: E402
from hgc.graphs import stochastic_block  # noqa: E402
from hgc.propagate import normalised_adjacency  # noqa: E402


def build_workload(device: torch.device, n: int, d: int):
    """A GCN layer in the two pieces the cost model separates."""
    g = stochastic_block(n=n, d=d, n_blocks=8, p_in=0.02, p_out=0.001, seed=0)
    s = normalised_adjacency(g).to(device)
    x = g.x.to(device)
    w = torch.randn(d, d, device=device)

    def layer() -> torch.Tensor:
        return torch.sparse.mm(s, x @ w)  # transform-first

    return g, layer


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--nodes", type=int, default=20000)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--minutes", type=float, default=5.0)
    p.add_argument("--out", type=Path, default=Path("results/platform_check.json"))
    args = p.parse_args()

    try:
        device = profiling.resolve_device(args.device)
    except profiling.DeviceUnavailable as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2
    record = env.capture()
    print(json.dumps(record, indent=2))

    g, layer = build_workload(device, args.nodes, args.dim)
    print(f"\nworkload: |V|={g.num_nodes} |E|={g.num_edges} d={args.dim} on {device}")

    warm = profiling.benchmark(layer, device=device, warmup=50, repeats=100)
    print(f"single-shot median {warm.median_ms:.4f} ms  CV {warm.cv:.2%}")

    rounds = max(4, int(args.minutes * 60 / 8))
    print(f"\ndrift test: {rounds} rounds, ~{args.minutes:.0f} min ...")
    # The drift figure says THAT the machine moved. This says why, and on a
    # box shared with other accounts that is the difference between a result
    # and a shrug.
    watcher = contention.Watcher(device, interval_s=2.0,
                                 enabled=device.type == "cuda").start()
    try:
        stab = profiling.stability_report(
            layer, device=device, rounds=rounds, gap_s=5.0, repeats=50
        )
    finally:
        watcher.stop()
    machine = watcher.report

    print(f"  medians  {['%.4f' % m for m in stab['medians_ms']]}")
    print(f"  spread   {stab['drift_pct']:.2f}%   across-round CV {stab['cv_across_rounds']:.2%}")
    print(f"  trend    Spearman {stab['trend_spearman']:+.3f}  "
          f"(first half {stab['first_half_mean_ms']:.4f} ms, "
          f"second half {stab['second_half_mean_ms']:.4f} ms)")
    print(f"  verdict  {stab['verdict']}")
    print(f"  machine  {contention.format_report(machine)}")
    if machine.get("verdict") == "shared_device":
        print(
            "\n  Another process held this GPU for the whole check, so the drift\n"
            "  figure above describes two workloads sharing one device and says\n"
            "  nothing about what this machine does when it is yours. Pick a free\n"
            "  device with CUDA_VISIBLE_DEVICES and re-run before calibrating."
        )

    if stab["verdict"] == "THROTTLING":
        print(
            "\n  Timings rise monotonically: the machine is throttling, which BIASES\n"
            "  every later measurement. Configurations timed at different moments are\n"
            "  not comparable. Lock application clocks, lengthen the cool-downs, or\n"
            "  take final timings on a stable GPU before calibrating."
        )
    elif stab["verdict"] == "jitter":
        print(
            f"\n  Scatter without a trend: clock-state jitter, not throttling. This is\n"
            f"  common-mode and largely cancels when configurations are interleaved\n"
            f"  and compared within the same window. Wall-clock as primary budget\n"
            f"  survives, with two conditions:\n"
            f"    - interleave the configurations you intend to match, do not time\n"
            f"      one exhaustively and then the other;\n"
            f"    - set the matching tolerance no tighter than the measured noise.\n"
            f"      Suggested epsilon for this machine: {stab['suggested_epsilon']:.0%}.\n"
            f"  Try locking clocks to collapse the bands:\n"
            f"    sudo nvidia-smi -lgc <freq>    # then re-run this check"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"environment": record, "single_shot": warm.as_dict(), "stability": stab,
         "contention": machine},
        indent=2,
    ))
    print(f"\nwritten to {args.out}")
    if stab["verdict"] in ("stable", "jitter") and machine.get("verdict") in (
            "shared_device", "throttled"):
        # A steady reading taken while the device was shared or externally
        # limited is steadily wrong, and returning success on it would let a
        # calibration proceed on the strength of this check.
        return 1
    return 0 if stab["verdict"] in ("stable", "jitter") else 1


if __name__ == "__main__":
    raise SystemExit(main())
