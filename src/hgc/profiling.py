"""Timing and memory measurement.

The primary budget is measured steady-state wall-clock time, so this module is
load-bearing. Everything here exists to stop a number being reported that
measures the harness rather than the workload.

Traps this module is built to avoid:

*   CUDA launches are asynchronous. Timing Python without synchronising
    measures submission, not execution.
*   The first iterations include context init, lazy library loading, allocator
    growth and kernel autotuning. They must not be timed.
*   Sparse-kernel latency distributions are skewed, so the median and a
    dispersion measure are reported rather than mean and standard deviation.
*   A laptop GPU throttles under sustained load. :func:`stability_report`
    exists to quantify that before any result depends on it.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, asdict
from typing import Callable

import torch

__all__ = ["Timing", "benchmark", "peak_memory", "stability_report", "resolve_device"]


class DeviceUnavailable(RuntimeError):
    """Raised with actionable instructions rather than a bare assertion."""


def resolve_device(name: str) -> torch.device:
    """Validate a requested device before any tensor touches it.

    Asking for CUDA against a CPU-only wheel otherwise fails deep inside
    torch's lazy init, which hides the real problem: the wrong build is
    installed.
    """
    device = torch.device(name)
    if device.type != "cuda":
        return device

    if not torch.cuda.is_available():
        cpu_only = "+cpu" in torch.__version__ or "cu" not in torch.__version__
        reason = (
            f"torch {torch.__version__} is a CPU-only build"
            if cpu_only
            else f"torch {torch.__version__} reports no usable CUDA device"
        )
        raise DeviceUnavailable(
            f"CUDA requested but unavailable: {reason}.\n\n"
            "  If this machine has an NVIDIA GPU, install a CUDA build:\n"
            "    .venv/bin/pip uninstall -y torch\n"
            "    .venv/bin/pip install torch --index-url "
            "https://download.pytorch.org/whl/cu129\n\n"
            "  Otherwise run with --device cpu. CPU timings are fine for\n"
            "  checking the pipeline, but coefficients fitted on CPU must not\n"
            "  be used to budget GPU experiments."
        )
    return device


@dataclass
class Timing:
    median_ms: float
    mean_ms: float
    p05_ms: float
    p95_ms: float
    iqr_ms: float
    cv: float           # coefficient of variation; the reproducibility number
    repeats: int
    device: str

    def as_dict(self) -> dict:
        return asdict(self)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(
    fn: Callable[[], object],
    *,
    device: torch.device | str = "cpu",
    warmup: int = 50,
    repeats: int = 100,
    blocks: int = 5,
    inner: int = 1,
) -> Timing:
    """Time ``fn`` and return a distribution, never a single number.

    ``repeats`` is split across ``blocks`` so drift over the measurement window
    shows up in the dispersion instead of hiding in a mean. ``inner`` repeats
    the call inside one timed region, for operations too fast to resolve
    individually.
    """
    device = torch.device(device)
    use_cuda = device.type == "cuda"

    for _ in range(warmup):
        fn()
    _sync(device)

    per_block = max(1, repeats // blocks)
    samples: list[float] = []

    for _ in range(blocks):
        for _ in range(per_block):
            if use_cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(inner):
                    fn()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / inner)
            else:
                t0 = time.perf_counter()
                for _ in range(inner):
                    fn()
                samples.append((time.perf_counter() - t0) * 1e3 / inner)

    samples.sort()
    n = len(samples)
    median = statistics.median(samples)
    mean = statistics.fmean(samples)
    stdev = statistics.pstdev(samples) if n > 1 else 0.0

    def pct(p: float) -> float:
        return samples[min(n - 1, max(0, int(round(p * (n - 1)))))]

    return Timing(
        median_ms=median,
        mean_ms=mean,
        p05_ms=pct(0.05),
        p95_ms=pct(0.95),
        iqr_ms=pct(0.75) - pct(0.25),
        cv=stdev / mean if mean > 0 else 0.0,
        repeats=n,
        device=str(device),
    )


def peak_memory(fn: Callable[[], object], device: torch.device | str = "cuda") -> dict:
    """Peak allocated and reserved bytes for one execution of ``fn``.

    Both are reported, baseline-subtracted. ``allocated`` is live tensor bytes
    and is the primary figure; ``reserved`` includes allocator cache and is a
    fragmentation diagnostic. ``empty_cache`` is called once before the
    measurement and never between timed iterations, where it would distort
    allocator behaviour.
    """
    device = torch.device(device)
    if device.type != "cuda":
        fn()
        return {"supported": False}

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_alloc = torch.cuda.memory_allocated(device)
    base_reserved = torch.cuda.memory_reserved(device)

    fn()
    torch.cuda.synchronize(device)

    return {
        "supported": True,
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
        "net_allocated": torch.cuda.max_memory_allocated(device) - base_alloc,
        "net_reserved": torch.cuda.max_memory_reserved(device) - base_reserved,
    }


def stability_report(
    fn: Callable[[], object], *, device: torch.device | str = "cuda",
    rounds: int = 10, gap_s: float = 5.0, repeats: int = 50,
) -> dict:
    """Re-time one configuration repeatedly over a long window.

    Run this BEFORE trusting any wall-clock result, especially on a laptop GPU
    or a shared notebook runtime. If the median drifts across rounds, the
    machine is throttling or contended and wall-clock-primary needs mitigation
    (locked clocks, cool-downs, or a different machine).

    The drift figure it returns belongs in the thesis as the empirical
    justification for the primary-budget decision.
    """
    medians: list[float] = []
    for i in range(rounds):
        t = benchmark(fn, device=device, warmup=20, repeats=repeats, blocks=1)
        medians.append(t.median_ms)
        if i < rounds - 1:
            time.sleep(gap_s)

    lo, hi = min(medians), max(medians)
    mean = statistics.fmean(medians)
    cv = statistics.pstdev(medians) / mean if mean > 0 else 0.0
    spread = (hi - lo) / mean if mean > 0 else float("nan")
    rho = _spearman(list(range(len(medians))), medians)

    # Spread alone cannot tell the two failure modes apart, and they have
    # opposite consequences. A monotone rise across rounds is throttling: it
    # BIASES every later measurement, so configurations timed at different
    # moments are not comparable. Scatter with no trend is clock-state jitter,
    # which is common-mode and cancels once configurations are interleaved.
    throttling = rho > 0.5 and spread > 0.05
    if throttling:
        verdict = "THROTTLING"
    elif spread > 0.05 or cv > 0.03:
        verdict = "jitter"
    else:
        verdict = "stable"

    return {
        "medians_ms": medians,
        "min_ms": lo,
        "max_ms": hi,
        "drift_pct": spread * 100,
        "cv_across_rounds": cv,
        "trend_spearman": rho,
        "first_half_mean_ms": statistics.fmean(medians[: len(medians) // 2]),
        "second_half_mean_ms": statistics.fmean(medians[len(medians) // 2 :]),
        "verdict": verdict,
        "suggested_epsilon": max(0.02, round(3 * cv, 3)),
    }


def _spearman(a: list[float], b: list[float]) -> float:
    """Rank correlation. Near +1 means a monotone rise, i.e. throttling."""
    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        for pos, i in enumerate(order):
            out[i] = float(pos)
        return out

    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (
        sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)
    ) ** 0.5
    return num / den if den else 0.0
