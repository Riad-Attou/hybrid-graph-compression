"""Environment capture.

Fitted coefficients describe a machine, not a graph. A coefficient reported
without the stack that produced it is not reproducible and not reviewable, so
every calibration artefact carries one of these records.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone

import torch

__all__ = ["capture", "as_json", "device_of", "mismatch"]


def _nvidia_smi() -> dict[str, str]:
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().splitlines()[0]
        keys = ("gpu_name", "gpu_memory", "driver", "power_limit", "max_sm_clock")
        return dict(zip(keys, (p.strip() for p in out.split(","))))
    except Exception:
        return {}


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            timeout=10, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def capture() -> dict:
    """Everything needed to interpret a timing number later."""
    rec: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        rec.update(
            {
                "cuda_runtime": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "device_name": torch.cuda.get_device_name(0),
                "device_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
                "device_count": torch.cuda.device_count(),
                # TF32 silently changes dense throughput and therefore the ratio
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            }
        )
        rec.update(_nvidia_smi())
    return rec


def device_of(record: dict | None) -> str | None:
    """The accelerator a record was taken on, or ``None`` if it names none.

    ``None`` is a real answer here and must not be filled in with a guess: a
    CPU-only record has no device, and every artefact written before the
    environment stamp existed carries no environment at all.
    """
    if not record:
        return None
    name = record.get("device_name")
    return name if isinstance(name, str) and name else None


def mismatch(recorded: dict | None, current: dict | None) -> str | None:
    """A message when two records name DIFFERENT accelerators, else ``None``.

    Silent whenever either side is unknown. Every budget in this project is a
    model fitted to one machine, so a coefficient carried across GPUs prices a
    different graph at the same nominal budget -- but an unstamped artefact is
    the normal state of everything recorded before this check existed, and
    refusing on it would stop the machine that produced it.
    """
    a, b = device_of(recorded), device_of(current)
    if a is None or b is None or a == b:
        return None
    return f"fitted on {a!r}, running on {b!r}"


def as_json(indent: int = 2) -> str:
    return json.dumps(capture(), indent=indent)


if __name__ == "__main__":
    print(as_json())
