"""The selector of thesis Algorithm 3, on synthetic dry runs.

``selector.select`` is the whole decision; these tests pin each of its three
exits and the boundary of the ceiling test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

CONNECTED = {0.9: (1.0, 0.0), 0.5: (1.0, 0.0)}
FRAGMENTED = {0.9: (1.0, 0.0), 0.5: (0.40, 0.30)}


def test_a_ceiling_that_binds_nowhere_gives_pure_contraction() -> None:
    from selector import select

    s = select(anchor=71.1, edgeless=55.8, slack=3.5,
               ceilings={0.9: 98.3, 0.5: 95.4}, deletion=FRAGMENTED)
    assert s["mu"] == 1.0 and s["step"] == 1 and s["binds_at"] == []
    assert s["connected"] is None          # never asked


def test_the_ceiling_binds_strictly_below_the_anchor() -> None:
    from selector import select

    at = select(anchor=95.0, edgeless=59.0, slack=3.5,
                ceilings={0.9: 98.5}, deletion=FRAGMENTED)
    assert at["binds_at"] == [] and at["mu"] == 1.0
    below = select(anchor=95.0, edgeless=59.0, slack=3.5,
                   ceilings={0.9: 98.49}, deletion=FRAGMENTED)
    assert below["binds_at"] == [0.9]


def test_deletion_that_stays_connected_gives_pure_deletion() -> None:
    from selector import select

    s = select(anchor=95.0, edgeless=59.0, slack=3.5,
               ceilings={0.9: 99.0, 0.5: 97.0}, deletion=CONNECTED)
    assert s["binds_at"] == [0.5]
    assert s["connected"] is True and s["mu"] == 0.0 and s["step"] == 2


def test_connectivity_is_read_at_the_lowest_budget_point_only() -> None:
    from selector import select

    lowest_ok = {0.9: (0.40, 0.30), 0.5: (0.995, 0.001)}
    s = select(anchor=95.0, edgeless=59.0, slack=3.5,
               ceilings={0.5: 97.0}, deletion=lowest_ok)
    assert s["connected"] is True and s["mu"] == 0.0


def test_cheap_fragmentation_gives_pure_deletion() -> None:
    from selector import select

    # The edgeless graph is as good as the anchor: deletion has nothing to lose.
    s = select(anchor=97.1, edgeless=97.2, slack=3.5,
               ceilings={0.9: 99.9, 0.5: 99.85}, deletion=FRAGMENTED)
    assert s["connected"] is False
    assert s["fragmentation_loss"] == pytest.approx(-0.1)
    assert s["ceiling_loss"] == pytest.approx(0.75)
    assert s["mu"] == 0.0 and s["step"] == 2


def test_both_limits_binding_gives_the_even_mixture() -> None:
    from selector import select

    s = select(anchor=95.09, edgeless=58.92, slack=3.49,
               ceilings={0.9: 99.36, 0.7: 98.49, 0.51: 97.53}, deletion=FRAGMENTED)
    assert s["binds_at"] == [0.7, 0.51]
    assert s["ceiling_loss"] == pytest.approx(1.05)
    assert s["mu"] == 0.5 and s["step"] == 3
