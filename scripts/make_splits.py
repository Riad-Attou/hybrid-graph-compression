"""Draw Shchur et al.'s splits once and commit them under splits/.

Coauthor CS / Physics and Amazon Computers / Photo ship no split. Their
protocol is 20 training and 30 validation nodes per class at random, the rest
test; ten such splits are drawn here from `datasets.SHCHUR_SEED`, bound to the
source file's SHA-256, and committed, so every run on every machine reads the
same ten. An existing file is never overwritten: a split that has been trained
on must not change.

    .venv/bin/python scripts/make_splits.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import _SHCHUR, DATASETS, SPLITS_DIR, write_shchur_splits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    SPLITS_DIR.mkdir(exist_ok=True)
    for name in _SHCHUR:
        out = SPLITS_DIR / f"{name}.json"
        if out.exists():
            print(f"{out.name}: exists, left as committed")
            continue
        source = ROOT / DATASETS[name]["archive"]
        if not source.exists():
            print(f"{name}: {source} not present, skipped")
            continue
        write_shchur_splits(source, out)
        print(f"{out.name}: written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
