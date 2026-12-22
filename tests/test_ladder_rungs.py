"""The ladder's budget rule, in one place: rungs fixed relative to the floor.

``b = floor + (1 - floor) * q`` for ``q`` in 0.8 ... 0.01, rounded to four
decimals -- six once a floor passes 0.99, where four decimals would merge the
near-floor rungs (as they do on Cora, CiteSeer and PubMed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_the_rungs_reproduce_the_ladders_already_committed() -> None:
    from ladder_rungs import rungs

    assert rungs(0.136027) == [0.8272, 0.6544, 0.4816, 0.3088, 0.2224, 0.1619, 0.1447]
    # Reddit's memory floor gives back its main ladder to within a budget point
    assert rungs(0.5041)[:4] == [0.9008, 0.8016, 0.7025, 0.6033]


def test_a_floor_above_0_99_keeps_seven_distinct_rungs() -> None:
    """CiteSeer's analytic floor: at four decimals 0.99903 and 0.99901 merge."""
    from ladder_rungs import rungs

    ladder = rungs(0.999)

    assert len(set(ladder)) == 7
    assert ladder == sorted(ladder, reverse=True)
    assert all(b > 0.999 for b in ladder)


def test_the_memory_floor_comes_from_a_fit(tmp_path) -> None:
    from ladder_rungs import memory_floor

    path = tmp_path / "cal.json"
    path.write_text(json.dumps({"datasets": {"reddit2 gcn hidden256 depth2": {
        "coefficients": {"per_node_mb": 0.0053715, "per_edge_mb": 2.40029e-5,
                         "const_mb": 145.97}}}}))

    floor = memory_floor(path, "reddit2 gcn hidden256 depth2", 232_965, 11_606_919)

    assert floor == pytest.approx(0.8338, abs=1e-4)


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data/planetoid/ind.cora.x").exists(),
                    reason="Planetoid data not present")
def test_the_analytic_floor_is_read_off_the_dataset(monkeypatch) -> None:
    """Width, classes and counts come from the loader, so the floor a script
    computes is the one gnn.py prices with."""
    from ladder_rungs import analytic_floor

    from hgc import cost

    monkeypatch.chdir(ROOT)
    price = cost.analytic_price_fn(d_in=1433, hidden=256, n_classes=7, depth=2)

    assert analytic_floor("cora") == pytest.approx(price(2708, 0) / price(2708, 5278))
