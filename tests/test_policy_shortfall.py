"""The cross-graph comparison of the method against every fixed choice.

``policy_shortfall`` reads its cells through the two table scripts; these tests
pin the arithmetic it applies to them on small synthetic tables.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _graph(means: dict[str, dict[float, float]], bold: set[tuple[str, float]] = frozenset()):
    return {"means": means,
            "bold": {a: {b: (a, b) in bold for b in cells} for a, cells in means.items()}}


def test_shortfall_is_measured_from_the_best_arm_at_each_point() -> None:
    from policy_shortfall import shortfalls

    gaps = shortfalls({"ER": {0.9: 95.0, 0.5: 80.0},
                       "JC": {0.9: 94.0, 0.5: 94.0},
                       "extra": {0.9: 95.5}})       # a column trained at one point only
    assert gaps["ER"] == {0.9: pytest.approx(0.5), 0.5: pytest.approx(14.0)}
    assert gaps["JC"] == {0.9: pytest.approx(1.5), 0.5: pytest.approx(0.0)}
    assert gaps["extra"] == {0.9: pytest.approx(0.0)}


def test_a_method_that_switches_arm_by_graph_is_scored_on_each_graph_s_arm() -> None:
    from policy_shortfall import summarise

    graphs = {
        "dense": _graph({"ER": {0.9: 95.0}, "JC": {0.9: 94.0}}, bold={("ER", 0.9)}),
        "sparse": _graph({"ER": {0.9: 60.0}, "JC": {0.9: 70.0}}, bold={("JC", 0.9)}),
    }
    switching = summarise(graphs, {"dense": "ER", "sparse": "JC"})
    assert switching["worst"] == pytest.approx(0.0)
    assert switching["bold"] == 2 and switching["points"] == 2
    fixed = summarise(graphs, {"dense": "JC", "sparse": "JC"})
    assert fixed["per_graph"] == {"dense": pytest.approx(1.0), "sparse": pytest.approx(0.0)}
    assert fixed["worst"] == pytest.approx(1.0)
    assert fixed["mean"] == pytest.approx(0.5)
    assert fixed["bold"] == 1


def test_the_share_regret_holds_the_plug_ins_fixed() -> None:
    from policy_shortfall import share_regret

    means = {"ER": {0.9: 95.0, 0.51: 88.0}, "LV + ER": {0.9: 95.0, 0.51: 94.8},
             "LV": {0.9: 94.9, 0.51: 94.0},
             "JC": {0.9: 99.0, 0.51: 99.0}}          # another pair: never consulted
    reg = share_regret(means, "LV")
    assert reg[0.0] == {0.9: pytest.approx(0.0), 0.51: pytest.approx(6.8)}
    assert reg[0.5] == {0.9: pytest.approx(0.0), 0.51: pytest.approx(0.0)}
    assert reg[1.0] == {0.9: pytest.approx(0.1), 0.51: pytest.approx(0.8)}


def test_the_methods_cover_every_graph_and_name_only_canonical_arms() -> None:
    from policy_shortfall import CANON, COMMITTED, FIXED, GRAPHS, OURS, candidates

    canonical = set(CANON.values())
    assert set(FIXED) <= canonical
    for arm_at in OURS.values():
        assert set(arm_at) == set(GRAPHS) and set(arm_at.values()) <= canonical
    # The committed method is the committed share on the committed pair.
    for g, (pair, mu) in COMMITTED.items():
        assert OURS["Ours, as committed"][g] == candidates(pair)[mu]


def test_reddit_s_ours_row_becomes_the_fixed_local_variation_mixture() -> None:
    from policy_shortfall import _canonical

    cells = {"Ours": {0.5: {"mean": 94.8, "bold": False}},
             "Loukas": {0.5: {"mean": 94.0, "bold": False}},
             "Redund.": {0.5: {"mean": 70.0, "bold": False}}}
    data = _canonical(cells, drop=set())
    assert set(data["means"]) == {"Ours", "LV", "Redund."}   # extras keep their name
    dropped = _canonical(cells, drop={"Ours"})
    assert "Ours" not in dropped["means"]
