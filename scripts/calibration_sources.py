"""Where a calibration's readings came from, and which machine took them.

Shared by :mod:`scripts.calibrate_memory` and :mod:`scripts.calibrate_runtime`,
which fit the two budget models from readings the sweeps already journalled.
A hardcoded list of file names under ``results/`` with no way to point it
anywhere else would make either script, run on a second machine, refit the
first machine's numbers under a new file name; and without a recorded device,
as ``calibrate.py`` records one, the two platforms' budget definitions would be
indistinguishable on disk.

That matters more here than it looks. Every budget in this project is a model
fitted to one GPU: ``budget 0.52`` names a different graph on different
hardware, and a fit pooled across two machines describes neither.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hgc import env  # noqa: E402

__all__ = ["RESULTS", "resolve", "by_device", "refuse_mixed"]

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

#: what an unstamped source is called in a grouping. The earliest results files
#: and calibration artefacts record no environment, and a source that names no
#: device is not evidence of a second machine -- only of an older file.
UNKNOWN = "unknown"


def resolve(name: str | Path) -> Path:
    """A bare file name means ``results/``; anything with a separator is a path.

    The default lists are bare names, so they keep working untouched, while a
    source from another machine can be given as a path without copying it into
    ``results/`` first.
    """
    path = Path(name)
    if path.is_absolute() or os.sep in str(name) or "/" in str(name):
        return path
    return RESULTS / path


def by_device(blobs: dict[str, dict]) -> dict[str, list[str]]:
    """Group source names by the accelerator their readings were taken on."""
    grouped: dict[str, list[str]] = {}
    for name, blob in blobs.items():
        device = env.device_of(blob.get("environment")) or UNKNOWN
        grouped.setdefault(device, []).append(name)
    return grouped


def refuse_mixed(grouped: dict[str, list[str]]) -> str | None:
    """A message when readings from two named machines would be pooled.

    Silent on ``unknown``: an unstamped source could be from either machine, and
    treating it as a second one would refuse every fit on the machine that
    wrote the current files.
    """
    known = sorted(d for d in grouped if d != UNKNOWN)
    if len(known) < 2:
        return None
    detail = "; ".join(f"{d}: {', '.join(sorted(grouped[d]))}" for d in known)
    return ("readings come from more than one machine, and a fit pooled across "
            f"them describes neither -- {detail}")
