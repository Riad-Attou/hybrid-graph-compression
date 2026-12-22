"""What the machine was doing while a number was measured.

:mod:`hgc.env` records the machine a coefficient describes -- its name, its
driver, its nameplate clock. That is enough to refuse a calibration fitted on
other hardware, and not nearly enough to trust a timing taken on hardware
shared with thirty other accounts and no scheduler.

The failure this module exists to catch is not a busy GPU. Separate GPUs do not
share SMs or memory, so a free device on a loaded box is a real device. The
failure is DRIFT ACROSS A SWEEP. A budget ladder runs for hours; its deletion
arms may be timed against a quiet chassis and its contraction arms against a
full one. Nothing errors, no row looks wrong, and the two arms are no longer
comparable to each other -- which is the whole content of a matched-budget
comparison. The project already learned the same lesson at smaller scale, when
two concurrent sweeps on the RTX 4060 Laptop GPU inflated both by about a factor
of two and cost two datasets.

So every timed region records what the accelerator actually did: the clock it
held rather than the clock it advertises, its temperature, why it was throttled
if it was, and who else was using the GPU. A sweep can then be SHOWN to have
been clean instead of assumed to have been.

Three distinctions the readings are useless without.

*   **Advertised versus achieved clock.** An RTX 3090 under its own sustained
    load sits near 1860 MHz against a 2100 MHz maximum, capped by its own 350 W
    board limit. That happens to a solo job too, and on its own it means
    nothing. :func:`summarise` reports it as ``sm_clock_frac`` so it can be
    regressed against step time later rather than guessed at.

*   **Benign versus serious throttle reasons.** ``SwPowerCap`` is the board
    obeying its own limit. ``HwThermalSlowdown``, ``HwPowerBrakeSlowdown`` and
    ``SyncBoost`` are the *chassis* limiting this GPU because of what the
    neighbours are doing -- ``SyncBoost`` most explicitly of all, since it slaves
    this GPU's clocks to another one in the same box. Those invalidate a
    cross-arm comparison; the power cap does not.

*   **A neighbour on this GPU versus a neighbour on that one.** Another process
    on the same device shares SMs and memory bandwidth with the measurement and
    ends it. A process on a different device is context, not contamination,
    until a serious throttle reason says otherwise.

Nothing here may raise. A missing ``nvidia-smi``, a CPU-only run or a driver
that refuses a query all produce a record saying so, because a guard that can
abort a fourteen-hour sweep is worse than no guard.
"""

from __future__ import annotations

import os
import statistics
import subprocess
import threading
import time

import torch

__all__ = [
    "THROTTLE_REASONS", "SERIOUS_REASONS", "decode_throttle",
    "physical_index", "sample", "summarise", "Watcher", "anchor_ms",
    "format_report", "CLOCK_SPREAD_TOLERANCE",
]

# NVML clocksThrottleReasons bitmask. The names are NVML's, shortened.
THROTTLE_REASONS: dict[int, str] = {
    0x0000000000000001: "gpu_idle",
    0x0000000000000002: "applications_clocks_setting",
    0x0000000000000004: "sw_power_cap",
    0x0000000000000008: "hw_slowdown",
    0x0000000000000010: "sync_boost",
    0x0000000000000020: "sw_thermal_slowdown",
    0x0000000000000040: "hw_thermal_slowdown",
    0x0000000000000080: "hw_power_brake_slowdown",
    0x0000000000000100: "display_clock_setting",
}

# The reasons that mean this GPU was limited by something OUTSIDE its own
# workload, and therefore that a timing taken here is not comparable with one
# taken when they were absent. `sw_power_cap` is deliberately not among them:
# a solo job on a 350 W board hits it constantly and it carries no information
# about the neighbours.
SERIOUS_REASONS: frozenset[str] = frozenset({
    "hw_slowdown",
    "sync_boost",
    "sw_thermal_slowdown",
    "hw_thermal_slowdown",
    "hw_power_brake_slowdown",
})

# Five sessions reproduce a step time on the RTX 4060 Laptop GPU to 1.0%. A
# clock that moves by more than this WITHIN one run cannot support that, so
# the run is marked rather than silently averaged.
CLOCK_SPREAD_TOLERANCE = 0.03

# Below this utilisation the sample is measuring the idle governor, not the
# workload, and every clock and throttle reading in it is about the wrong
# thing. This is not a refinement: the first real run through this module read
# `sw_thermal_slowdown` and a 52% clock spread off the RTX 4060 Laptop GPU at
# 58 C drawing 27 W, because most of its samples landed between phases while
# the device sat idle. An idle laptop GPU parks its clocks and flickers the
# thermal governor; counting that as contention would condemn every short run.
BUSY_UTILISATION_PCT = 20.0

_GPU_FIELDS = (
    "uuid", "index", "clocks.sm", "clocks.max.sm", "clocks.mem",
    "temperature.gpu", "power.draw", "power.limit", "utilization.gpu",
    "utilization.memory", "memory.used", "memory.total",
    "clocks_throttle_reasons.active",
)


def decode_throttle(mask: int | str | None) -> list[str]:
    """Bitmask to reason names, sorted. Unknown bits are kept as hex.

    Kept rather than dropped: a bit this table does not know about is exactly
    the case where the reading matters and the code is out of date.
    """
    if mask is None or mask == "":
        return []
    if isinstance(mask, str):
        try:
            mask = int(mask, 16) if mask.lower().startswith("0x") else int(mask)
        except ValueError:
            return []
    names = [name for bit, name in THROTTLE_REASONS.items() if mask & bit]
    unknown = mask & ~sum(THROTTLE_REASONS)
    if unknown:
        names.append(hex(unknown))
    return sorted(names)


def _smi(query: str, fields: tuple[str, ...], timeout: float = 10.0) -> list[list[str]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--{query}={','.join(fields)}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout, check=True,
        ).stdout.strip()
    except Exception:                                           # noqa: BLE001
        return []
    if not out:
        return []
    return [[cell.strip() for cell in line.split(",")] for line in out.splitlines()]


def _enforced_power_limit_w() -> float | None:
    """The board power limit currently in force, in watts.

    Read separately because ``--query-gpu=power.limit`` returns ``[N/A]`` on the
    RTX 4060 Laptop GPU this project calibrated on, where the answer matters
    most: that card is enforcing 35 W of a possible 140 W, so its clocks -- and
    every step time ever fitted on it -- describe a power profile that nothing
    in the recorded environment names. A sweep run at 35 W and one run at 55 W
    are two machines. This is queried only when the cheap field is missing, so
    on a server that reports it properly the call never happens.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "-q", "-d", "POWER"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except Exception:                                           # noqa: BLE001
        return None
    for line in out.splitlines():
        if "Current Power Limit" in line:
            value = line.split(":", 1)[-1].strip().removesuffix(" W")
            try:
                return float(value)
            except ValueError:
                continue
    return None


def _number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _uuid_of(device: torch.device | str | int | None) -> str | None:
    """The physical UUID behind a torch device index.

    Indices are the wrong handle. ``CUDA_VISIBLE_DEVICES=5`` makes physical GPU
    5 into ``cuda:0``, so a record that stored the torch index would name the
    wrong board -- and on this project's cluster that is the normal way to run,
    since picking a free device is how you avoid sharing one. The UUID survives
    the remapping.
    """
    if not torch.cuda.is_available():
        return None
    if device is None:
        index = torch.cuda.current_device()
    elif isinstance(device, int):
        index = device
    else:
        index = torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
    try:
        raw = getattr(torch.cuda.get_device_properties(index), "uuid", None)
    except Exception:                                           # noqa: BLE001
        return None
    if raw is None:
        return None
    text = str(raw)
    return text if text.startswith("GPU-") else f"GPU-{text}"


def physical_index(device: torch.device | str | int | None = None) -> int | None:
    """The ``nvidia-smi`` index of a torch device, or ``None`` if unknowable."""
    uuid = _uuid_of(device)
    if uuid is None:
        return None
    for row in _smi("query-gpu", ("uuid", "index")):
        if len(row) >= 2 and row[0] == uuid:
            return int(row[1]) if row[1].isdigit() else None
    return None


def sample(device: torch.device | str | int | None = None) -> dict:
    """One instantaneous reading of this GPU and its neighbours.

    Cheap and CPU-side: it queries NVML through ``nvidia-smi`` and never
    touches the accelerator, so calling it inside a timed sweep perturbs
    nothing measurable.
    """
    rec: dict[str, object] = {"t": time.time()}
    uuid = _uuid_of(device)
    if uuid is None:
        rec["available"] = False
        rec["reason"] = ("no CUDA device" if not torch.cuda.is_available()
                         else "torch exposes no device UUID")
        return rec

    rows = _smi("query-gpu", _GPU_FIELDS)
    if not rows:
        rec["available"] = False
        rec["reason"] = "nvidia-smi unavailable or refused the query"
        return rec

    by_uuid = {row[0]: row for row in rows if row}
    mine = by_uuid.get(uuid)
    if mine is None or len(mine) < len(_GPU_FIELDS):
        rec["available"] = False
        rec["reason"] = f"device {uuid} absent from nvidia-smi output"
        return rec

    keys = ("uuid", "index", "sm_clock_mhz", "max_sm_clock_mhz", "mem_clock_mhz",
            "temperature_c", "power_w", "power_limit_w", "util_gpu_pct",
            "util_mem_pct", "memory_used_mb", "memory_total_mb", "throttle_mask")
    read = dict(zip(keys, mine))
    rec["available"] = True
    rec["uuid"] = uuid
    rec["index"] = int(read["index"]) if read["index"].isdigit() else None
    for key in ("sm_clock_mhz", "max_sm_clock_mhz", "mem_clock_mhz",
                "temperature_c", "power_w", "power_limit_w", "util_gpu_pct",
                "util_mem_pct", "memory_used_mb", "memory_total_mb"):
        rec[key] = _number(read[key])
    if rec["power_limit_w"] is None:
        rec["power_limit_w"] = _enforced_power_limit_w()
    rec["throttle"] = decode_throttle(read["throttle_mask"])

    # Neighbours. Processes on OUR device share SMs with the measurement;
    # processes elsewhere in the chassis are the thermal and power context.
    own = os.getpid()
    here, elsewhere = [], []
    for row in _smi("query-compute-apps", ("pid", "gpu_uuid", "used_memory")):
        if len(row) < 3:
            continue
        pid = int(row[0]) if row[0].isdigit() else None
        if pid == own:
            continue
        entry = {"pid": pid, "used_mb": _number(row[2])}
        (here if row[1] == uuid else elsewhere).append(entry)
    rec["foreign_here"] = here
    rec["foreign_elsewhere"] = len(elsewhere)

    # Chassis load: how hard the OTHER boards are being driven. This is the
    # quantity that moves inlet air temperature, and therefore this board's
    # sustainable clock, without ever appearing in this board's own utilisation.
    others = [_number(row[8]) for row in rows
              if row and row[0] != uuid and len(row) > 8]
    others = [value for value in others if value is not None]
    rec["neighbour_util_pct"] = others
    rec["neighbours_busy"] = sum(1 for value in others if value > 10.0)

    try:
        rec["load_average_1m"] = os.getloadavg()[0]
    except OSError:
        pass
    return rec


def summarise(samples: list[dict]) -> dict:
    """Reduce a run's samples to a row that can be journalled and regressed.

    The verdict is deliberately coarse and deliberately ordered by what it
    costs the analysis:

    ``shared_device``
        another process held the same GPU. The timing measures two workloads.
    ``throttled``
        the chassis limited this board. Comparable only with other runs that
        were limited the same way, which in practice means: not comparable.
    ``unstable``
        the clock moved by more than :data:`CLOCK_SPREAD_TOLERANCE` within the
        run, or the set of neighbouring processes changed under it. The run is
        internally inconsistent even if nothing outside it changed.
    ``clean``
        nothing above. Accuracy and peak memory are unaffected by any of these
        verdicts; only timings are.
    ``unknown``
        no reading was obtained. Not the same as clean, and must not be
        collapsed into it.
    """
    usable = [s for s in samples if s.get("available")]
    if not usable:
        reason = next((s.get("reason") for s in samples if s.get("reason")), None)
        return {"verdict": "unknown", "samples": len(samples),
                "reason": reason or "no samples taken"}

    # Clocks, temperature, power and throttle reasons are judged only over the
    # samples that caught the device WORKING. Who else was using the GPU is
    # judged over all of them: a neighbour holding this GPU matters whether or
    # not we happened to be mid-kernel when the sampler looked.
    busy = [s for s in usable
            if isinstance(s.get("util_gpu_pct"), (int, float))
            and s["util_gpu_pct"] >= BUSY_UTILISATION_PCT]

    def series(key: str, over: list[dict] | None = None) -> list[float]:
        return [s[key] for s in (usable if over is None else over)
                if isinstance(s.get(key), (int, float)) and s[key] is not None]

    clocks = series("sm_clock_mhz", busy)
    maxima = series("max_sm_clock_mhz", busy)
    temps = series("temperature_c", busy)
    powers = series("power_w", busy)
    utils = series("util_gpu_pct")

    out: dict[str, object] = {"samples": len(usable), "busy_samples": len(busy)}
    if utils:
        out["util_gpu_pct_median"] = statistics.median(utils)
    if clocks:
        median = statistics.median(clocks)
        out["sm_clock_mhz_median"] = median
        out["sm_clock_mhz_min"] = min(clocks)
        out["sm_clock_mhz_max"] = max(clocks)
        out["sm_clock_spread"] = (max(clocks) - min(clocks)) / median if median else 0.0
        if maxima and max(maxima) > 0:
            # The single number worth regressing step time against later.
            out["sm_clock_frac"] = median / max(maxima)
    if temps:
        out["temperature_c_max"] = max(temps)
        out["temperature_c_median"] = statistics.median(temps)
    if powers:
        out["power_w_median"] = statistics.median(powers)

    seen: set[str] = set()
    counts: dict[str, int] = {}
    for s in busy:
        for reason in (s.get("throttle") or ()):
            seen.add(reason)
            counts[reason] = counts.get(reason, 0) + 1
    seen.discard("gpu_idle")
    counts.pop("gpu_idle", None)
    out["throttle_seen"] = sorted(seen)
    serious = sorted(seen & SERIOUS_REASONS)
    out["throttle_serious"] = serious
    # Presence decides the verdict, because a reason asserted at all means the
    # clock was not the workload's to set. The FRACTION is what tells a
    # permanent condition of the machine -- which biases every run equally and
    # so survives a ratio -- from one that came and went under this run, which
    # does not. Mining the journals needs the second; the verdict is the first.
    if busy:
        out["throttle_fraction"] = {r: counts[r] / len(busy) for r in sorted(counts)}

    limits = sorted({s["power_limit_w"] for s in usable
                     if isinstance(s.get("power_limit_w"), (int, float))})
    if limits:
        out["power_limit_w"] = limits[-1]
        # Dynamic boost can move a mobile GPU's board limit mid-run. Two runs
        # under two limits are two machines, and nothing else in the record
        # says so.
        if len(limits) > 1:
            out["power_limit_w_seen"] = limits

    here_ever: set[int | None] = set()
    for s in usable:
        here_ever.update(p["pid"] for p in (s.get("foreign_here") or ()))
    out["foreign_on_device"] = sorted(p for p in here_ever if p is not None)

    neighbour_counts = [s.get("neighbours_busy") for s in usable
                        if isinstance(s.get("neighbours_busy"), int)]
    if neighbour_counts:
        out["neighbours_busy_max"] = max(neighbour_counts)
        out["neighbours_busy_min"] = min(neighbour_counts)
        # A changing neighbour count is the drift signature: the run began in
        # one machine and ended in another.
        out["neighbourhood_changed"] = (max(neighbour_counts)
                                        != min(neighbour_counts))
    loads = series("load_average_1m")
    if loads:
        out["load_average_1m_max"] = max(loads)

    if here_ever:
        out["verdict"] = "shared_device"
    elif not busy:
        # The sampler never caught the device working, so nothing here
        # describes the run. Not clean; not throttled either.
        out["verdict"] = "unknown"
        out["reason"] = ("no sample caught the device above "
                         f"{BUSY_UTILISATION_PCT:.0f}% utilisation")
    elif serious:
        out["verdict"] = "throttled"
    elif (out.get("sm_clock_spread", 0.0) > CLOCK_SPREAD_TOLERANCE
          or out.get("neighbourhood_changed", False)
          or "power_limit_w_seen" in out):
        out["verdict"] = "unstable"
    else:
        out["verdict"] = "clean"
    return out


class Watcher:
    """Sample the machine on a background thread for the length of a ``with``.

    Always takes a reading on entry and on exit, so a region shorter than one
    interval is still recorded rather than producing an empty summary.

    >>> with Watcher(device) as w:     # doctest: +SKIP
    ...     result = train_once(...)
    >>> row.update(contention=w.report)     # doctest: +SKIP
    """

    def __init__(self, device: torch.device | str | int | None = None,
                 interval_s: float = 5.0, enabled: bool = True) -> None:
        self.device = device
        self.interval_s = max(0.5, float(interval_s))
        self.enabled = enabled
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.samples.append(sample(self.device))
            except Exception:                                   # noqa: BLE001
                # A guard that can end a sweep is worse than no guard.
                return

    def start(self) -> "Watcher":
        """Begin sampling. Idempotent, and never raises."""
        if not self.enabled or self._thread is not None:
            return self
        try:
            self.samples.append(sample(self.device))
        except Exception:                                       # noqa: BLE001
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="hgc-contention")
        self._thread.start()
        return self

    def stop(self) -> "Watcher":
        """Stop sampling and take the closing reading. Idempotent.

        ``start``/``stop`` exist beside the context manager because the sweep
        that needs this most calls it from inside a ``try`` forty columns deep,
        where another block would cost the whole timed call an indent level.
        """
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=self.interval_s + 10.0)
            self._thread = None
            if self.enabled:
                try:
                    self.samples.append(sample(self.device))
                except Exception:                               # noqa: BLE001
                    pass
        return self

    def __enter__(self) -> "Watcher":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def report(self) -> dict:
        if not self.enabled:
            return {"verdict": "unknown", "samples": 0, "reason": "disabled"}
        return summarise(self.samples)


def anchor_ms(device: torch.device | str = "cuda", *, size: int = 4096,
              repeats: int = 30) -> dict:
    """Time a fixed reference workload, identical in every session.

    The per-run record above says what the machine reported. This says what it
    DELIVERED, which is the quantity that actually matters and the only one
    that catches a slowdown the driver never reports. Run it at the start and
    the end of a sweep: if the anchor moves, every timing between the two
    readings is suspect, whatever the throttle bits said.

    Deliberately a dense square matmul rather than anything resembling the
    workload. It is compute-bound and so tracks the clock almost linearly, it
    is identical on every machine and at every budget, and at 4096 it runs
    several milliseconds on the hardware this project uses -- above the
    kernel-launch floor below which the GPU is unsaturated and timing measures
    the harness.
    """
    from hgc import profiling

    dev = torch.device(device)
    rec: dict[str, object] = {"size": size, "device": str(dev)}
    if dev.type == "cuda" and not torch.cuda.is_available():
        rec["error"] = "cuda unavailable"
        return rec
    try:
        a = torch.randn(size, size, device=dev)
        b = torch.randn(size, size, device=dev)
        timing = profiling.benchmark(lambda: a @ b, device=dev,
                                     warmup=5, repeats=repeats, blocks=3)
    except Exception as exc:                                    # noqa: BLE001
        rec["error"] = repr(exc)
        return rec
    rec.update(timing.as_dict())
    # 2 n^3 flops, reported so a reading is interpretable without knowing the
    # size that produced it.
    rec["tflops"] = 2.0 * size ** 3 / (timing.median_ms * 1e-3) / 1e12
    del a, b
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def format_report(report: dict) -> str:
    """One line for a sweep's console output."""
    verdict = report.get("verdict", "unknown")
    if verdict == "unknown":
        return f"contention: unknown ({report.get('reason', 'no reading')})"
    bits = [f"contention: {verdict}"]
    if "sm_clock_frac" in report:
        bits.append(f"clock {100 * report['sm_clock_frac']:.0f}% of max")
    if "temperature_c_max" in report:
        bits.append(f"{report['temperature_c_max']:.0f} C")
    if report.get("neighbours_busy_max") is not None:
        bits.append(f"{report['neighbours_busy_max']} busy neighbours")
    if report.get("throttle_serious"):
        bits.append("throttled by " + ",".join(report["throttle_serious"]))
    if report.get("foreign_on_device"):
        bits.append("SHARING DEVICE with pid "
                    + ",".join(str(p) for p in report["foreign_on_device"]))
    return ", ".join(bits)
