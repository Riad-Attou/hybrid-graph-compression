"""The per-arm budget map inverts a measured runtime curve.

A wrong inversion would build every arm of the comparison table at the wrong
graph while the journal recorded the right target, and nothing downstream of
the journal would show it. So the inversion is held to exact values, not to
smoke.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from budget_map import MAX_EXTRAPOLATION, arm_key, nominal_for  # noqa: E402

#: A pure pair-merging arm's shape: it measures cheaper than it is priced.
CURVE = [[1.0, 1.0], [0.95, 0.935], [0.90, 0.868], [0.85, 0.809], [0.80, 0.750]]


def test_a_measured_point_inverts_to_its_own_nominal() -> None:
    for nominal, achieved in CURVE:
        got, extrapolated = nominal_for(CURVE, achieved)
        assert got == pytest.approx(nominal, abs=1e-12)
        assert not extrapolated


def test_between_points_is_linear_interpolation() -> None:
    # halfway between (0.90, 0.868) and (0.95, 0.935) in achieved terms
    got, extrapolated = nominal_for(CURVE, (0.868 + 0.935) / 2)
    assert got == pytest.approx(0.925, abs=1e-12)
    assert not extrapolated


def test_an_arm_that_measures_cheap_is_built_at_a_looser_nominal() -> None:
    """The whole point: a pair-merging arm reaches 0.80 measured well above 0.80."""
    got, _ = nominal_for(CURVE, 0.80)
    assert 0.84 < got < 0.85


def test_extrapolation_is_flagged_and_bounded() -> None:
    got, extrapolated = nominal_for(CURVE, 0.750 - MAX_EXTRAPOLATION / 2)
    assert extrapolated
    assert got < 0.80
    with pytest.raises(ValueError, match="below the lowest measured point"):
        nominal_for(CURVE, 0.750 - 2 * MAX_EXTRAPOLATION)


def test_a_non_monotone_curve_is_refused() -> None:
    bad = [[1.0, 1.0], [0.95, 0.90], [0.90, 0.92]]
    with pytest.raises(ValueError, match="not strictly increasing"):
        nominal_for(bad, 0.91)


def test_the_anchor_maps_to_itself_and_nothing_lies_above_it() -> None:
    assert nominal_for(CURVE, 1.0)[0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="above the anchor"):
        nominal_for(CURVE, 1.01)


def test_the_key_ignores_what_an_arm_never_consults() -> None:
    """At mix 0 the matching is never read, and the cap reaches only Ward."""
    common = dict(dataset="ogbn-arxiv", arch="gcn", depth=2,
                  deletion="resistance", reweight="inverse_prob")
    assert arm_key(matching="ward", mix=0.0, size_cap=4, **common) == \
        arm_key(matching="loukas", mix=0.0, size_cap=None, **common)
    assert arm_key(matching="loukas", mix=1.0, size_cap=4, **common) == \
        arm_key(matching="loukas", mix=1.0, size_cap=None, **common)
    assert arm_key(matching="ward", mix=1.0, size_cap=4, **common) != \
        arm_key(matching="ward", mix=1.0, size_cap=14111, **common)


# ── A dataset's own ladder: the edgeless graph, the floor point, the clock ────

def _row(budget, step, *, clock=1550.0, mix=0.0, matching="random", deletion="random",
         reweight="none", size_cap=None, n=1000, m=5000):
    return {"dataset": "flickr", "arch": "gcn", "depth": 2, "budget_ratio": budget,
            "mix": mix, "matching": matching, "deletion": deletion, "reweight": reweight,
            "size_cap": size_cap, "step_ms": step, "n_nodes": n, "n_edges": m,
            "m_original": 5000, "contention": {"sm_clock_mhz_median": clock}}


def _write(path, rows):
    import json
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _ladder(tmp_path, repeat_clock):
    """An anchor at 20 ms, an edgeless graph at 17 ms (measured floor 0.85),
    random deletion down to nominal 0.90, a contraction arm, and a repeat of the
    anchor and edgeless graph at ``repeat_clock``."""
    edgeless = dict(matching="edgeless", deletion="all", m=0)
    _write(tmp_path / "lad.jsonl", [
        _row(1.0, 20.0), _row(1.0, 20.0), _row(None, 17.0, **edgeless),
        _row(None, 17.0, **edgeless),
        _row(0.95, 19.0, m=3500), _row(0.90, 18.0, m=1700),
        _row(0.95, 18.6, mix=1.0, matching="ward", deletion="resistance",
             reweight="inverse_prob", size_cap=4, n=900, m=4800),
        _row(0.90, 17.4, mix=1.0, matching="ward", deletion="resistance",
             reweight="inverse_prob", size_cap=4, n=800, m=4600)])
    scale = (1550.0 / repeat_clock) ** 0.2            # a faster clock runs faster
    _write(tmp_path / "rep.jsonl", [
        _row(1.0, 20.0 * scale, clock=repeat_clock),
        _row(None, 17.0 * scale, clock=repeat_clock, **edgeless)])


def test_a_deletion_curve_ends_on_the_edgeless_graph(tmp_path, monkeypatch) -> None:
    """Without the floor point a target just above the measured floor lies past
    what may be extrapolated; with it, it interpolates, and deletion is never
    asked to build below its own price floor."""
    import budget_map
    monkeypatch.setattr(budget_map, "RESULTS", tmp_path)
    _ladder(tmp_path, repeat_clock=1700.0)

    m = budget_map.build(["lad"], ["rep"], price_floor=0.86)

    assert m["measured_floor"] == pytest.approx(0.85)
    deletion = m["arms"][budget_map.arm_key(
        dataset="flickr", arch="gcn", depth=2, matching="random", mix=0.0,
        deletion="random", reweight="none", size_cap=None)]["points"]
    assert [0.86, pytest.approx(0.85)] in deletion
    target = 0.85 + 0.01 * (1 - 0.85)                 # the ladder's q = 0.01
    nominal, extrapolated = nominal_for(deletion, target)
    assert 0.86 < nominal < 0.90 and not extrapolated
    without = [p for p in deletion if p[0] != 0.86]
    with pytest.raises(ValueError, match="below the lowest measured point"):
        nominal_for(without, target)
    contraction = m["arms"][budget_map.arm_key(
        dataset="flickr", arch="gcn", depth=2, matching="ward", mix=1.0,
        deletion="resistance", reweight="inverse_prob", size_cap=4)]["points"]
    assert all(p[0] != 0.86 for p in contraction)    # only deletion ends there


def test_the_elasticity_is_measured_where_the_clocks_differ(tmp_path, monkeypatch) -> None:
    import budget_map
    monkeypatch.setattr(budget_map, "RESULTS", tmp_path)
    _ladder(tmp_path, repeat_clock=1700.0)

    e, pairs = budget_map.elasticity(["lad"], ["rep"], fallback=0.5)

    assert len(pairs) == 2 and e == pytest.approx(0.2)  # the anchor and the edgeless graph


def test_the_elasticity_is_carried_only_where_it_is_unidentified(tmp_path, monkeypatch) -> None:
    import budget_map
    monkeypatch.setattr(budget_map, "RESULTS", tmp_path)
    _ladder(tmp_path, repeat_clock=1560.0)              # under 2% apart

    assert budget_map.elasticity(["lad"], ["rep"], fallback=0.209) == (0.209, [])
    with pytest.raises(SystemExit, match="no graph timed twice"):
        budget_map.elasticity(["lad"], ["rep"])


def test_a_new_datasets_price_never_overwrites_the_shared_one() -> None:
    import subprocess
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "scripts/calibrate_runtime.py",
                           "price_boot_nowhere.json"], cwd=root,
                          capture_output=True, text=True)
    assert done.returncode == 2 and "shared price" in done.stderr


def test_without_normalisation_the_floor_is_the_mean_of_both_readings(tmp_path, monkeypatch) -> None:
    """Flickr's map reads raw ratios: the clock the power cap sets per graph is
    not a correction, and the floor is the start and end readings averaged."""
    import budget_map
    monkeypatch.setattr(budget_map, "RESULTS", tmp_path)
    _ladder(tmp_path, repeat_clock=1550.0)             # same clock: raw = normalised
    edgeless = dict(matching="edgeless", deletion="all", m=0)
    _write(tmp_path / "rep.jsonl", [_row(1.0, 20.2), _row(None, 17.6, **edgeless)])

    m = budget_map.build(["lad"], ["rep"], price_floor=0.86, normalise=False)

    assert m["clock_elasticity"] == 0.0 and m["clock_normalised"] is False
    assert m["floor_start"] == pytest.approx(0.85)
    assert m["floor_end"] == pytest.approx(17.6 / 20.2)
    assert m["measured_floor"] == pytest.approx((0.85 + 17.6 / 20.2) / 2)
    assert m["anchor_drift"] == pytest.approx(0.01)


def test_raw_ratios_need_no_clock_difference(tmp_path, monkeypatch) -> None:
    """A warm session whose clocks never moved 2% identifies no elasticity;
    that is fatal only where the ratios depend on one."""
    import budget_map
    monkeypatch.setattr(budget_map, "RESULTS", tmp_path)
    _ladder(tmp_path, repeat_clock=1560.0)

    assert budget_map.build(["lad"], ["rep"], normalise=False)["clock_elasticity"] == 0.0
    with pytest.raises(SystemExit, match="no graph timed twice"):
        budget_map.build(["lad"], ["rep"])
