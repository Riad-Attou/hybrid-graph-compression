"""The scorer for the predictions committed before the runs.

It applies each prediction's stated rule to the journals and nothing else: it
reads, it never writes, so a prediction can only be scored, not revised. These
tests pin the rules on small synthetic journals.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _journal(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_welch_is_the_unpaired_two_sample_statistic() -> None:
    from score_predictions import welch

    diff, t = welch([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert diff == 0.0 and t == 0.0
    diff, t = welch([2.0, 3.0, 4.0], [1.0, 2.0, 3.0])
    assert diff == pytest.approx(1.0) and t == pytest.approx(1.0 / (2 / 3) ** 0.5)


def test_a_bracket_passes_only_inside_its_ends() -> None:
    from score_predictions import bracket

    assert bracket([94.0, 94.2], 93.55, 94.99)["pass"]
    assert not bracket([95.0, 95.1], 93.55, 94.99)["pass"]
    assert bracket([95.0, 95.1], 93.55, 94.99)["mean"] == pytest.approx(95.05)


def test_errored_rows_never_count(tmp_path) -> None:
    from score_predictions import values

    _journal(tmp_path / "j.jsonl", [{"test_deployed": 0.9}, {"error": "oom"},
                                    {"test_deployed": 0.8}])

    assert values(tmp_path / "j.jsonl", "test_deployed", scale=100) == [90.0, 80.0]


def _dry(matching, budget, ceiling, mix=1.0, size_cap=None):
    return {"matching": matching, "budget_ratio": budget, "mix": mix,
            "ceiling_train": ceiling, "size_cap": size_cap, "dry_run": True}


def test_tolokers_ceilings_hold_when_structure_buys_no_purity(tmp_path) -> None:
    """Within 2 points of the capped control at every rung, below 0.90 at the
    tightest."""
    from score_predictions import score_tolokers_ceilings

    _journal(tmp_path / "dry_tolokers_external.dryrun.jsonl", [
        _dry("algebraic_jc", 0.8272, 0.980), _dry("loukas", 0.8272, 0.975),
        _dry("algebraic_jc", 0.1447, 0.890), _dry("loukas", 0.1447, 0.885),
        _dry("algebraic_jc", 0.1447, 0.95, mix=0.5)])        # a mixture: ignored
    _journal(tmp_path / "dry_tolokers_ward4.dryrun.jsonl", [
        _dry("ward", 0.8272, 0.97, size_cap=4), _dry("ward", 0.1447, 0.88, size_cap=4)])
    _journal(tmp_path / "dry_tolokers_randmatch.dryrun.jsonl", [
        _dry("random_matching", 0.8272, 0.970, size_cap=4),
        _dry("random_matching", 0.1447, 0.894, size_cap=4)])

    verdict = score_tolokers_ceilings(tmp_path)

    assert verdict["within_2_points"] and verdict["tightest_below_0.90"]
    assert verdict["pass"] and not verdict["revisit_mix"]


def test_tolokers_ceilings_fail_and_ask_for_the_revisit_when_jc_buys_purity(tmp_path) -> None:
    from score_predictions import score_tolokers_ceilings

    _journal(tmp_path / "dry_tolokers_external.dryrun.jsonl", [
        _dry("algebraic_jc", 0.1447, 0.93), _dry("loukas", 0.1447, 0.89)])
    _journal(tmp_path / "dry_tolokers_randmatch.dryrun.jsonl", [
        _dry("random_matching", 0.1447, 0.894, size_cap=4)])

    verdict = score_tolokers_ceilings(tmp_path)

    assert not verdict["pass"]
    assert verdict["revisit_mix"]                           # tolokers' one stated revisit


def test_reddit2_ceilings_give_the_bound_and_the_corner_revisit(tmp_path) -> None:
    """Reddit2: each contraction cell's ceiling_train and ceiling_train - s, and
    the revisit if any pure-JC ceiling is below 0.98."""
    from score_predictions import reddit2_ceilings

    _journal(tmp_path / "dry_reddit2_external.dryrun.jsonl", [
        _dry("algebraic_jc", 0.9668, 0.9960), _dry("algebraic_jc", 0.8354, 0.9790),
        _dry("loukas", 0.8354, 0.9900)])

    table, revisit = reddit2_ceilings(tmp_path)

    jc = [r for r in table if r["matching"] == "algebraic_jc"]
    assert jc[0]["bound"] == pytest.approx(99.60 - 3.50)
    assert revisit                                          # 0.9790 < 0.98


def _runs(path: Path, field: str, values: list[float]) -> None:
    _journal(path, [{field: v} for v in values])


def test_small_graphs_score_each_on_its_own_metric_and_reference(tmp_path) -> None:
    """small-anchor-matches-published within 4 points of the published GCN;
    small-edges-help the graph's worth at least half the published gap
    (Planetoid: at least 5); small-ceilings-high every pure-contraction ceiling
    at least 0.95."""
    from score_predictions import score_small_graphs

    _runs(tmp_path / "amazon-photo_anchor.jsonl", "test_deployed", [0.90, 0.91])
    _runs(tmp_path / "amazon-photo_edgeless.jsonl", "test_deployed", [0.78, 0.79])
    _journal(tmp_path / "dry_amazon-photo_external.dryrun.jsonl",
             [_dry("algebraic_jc", 0.9907, 0.99), _dry("loukas", 0.959, 0.96)])
    _runs(tmp_path / "questions_anchor.jsonl", "test_roc_auc", [0.70, 0.71])
    _runs(tmp_path / "questions_edgeless.jsonl", "test_roc_auc", [0.69, 0.70])

    verdict = score_small_graphs(tmp_path)

    photo = verdict["amazon-photo"]
    assert photo["anchor_matches_published"] and photo["edges_help"]  # 90.5 vs 91.2; 12.0 >= 10.8
    assert photo["ceilings_high"]
    questions = verdict["questions"]
    assert not questions["anchor_matches_published"]         # 70.5 vs 76.09: outside 4
    assert not questions["edges_help"]                       # 1.0 < half of 5.75
    assert questions["ceilings_high"] is None                # no dry run yet
    assert verdict["cora"]["anchor_matches_published"] is None  # not run at all


#: (journal group, matching, deletion, mix) for each of the ladder's nine core arms.
_ARMS = {"Random": ("del_random", "random", "random", 0.0),
         "ER": ("del_res", "random", "resistance", 0.0),
         "RandMatch": ("randmatch", "random_matching", "resistance", 1.0),
         "Ward4": ("ward4", "ward", "resistance", 1.0),
         "Ward4+ER": ("ward4", "ward", "resistance", 0.5),
         "JC": ("external", "algebraic_jc", "resistance", 1.0),
         "JC+ER": ("external", "algebraic_jc", "resistance", 0.5),
         "Loukas": ("external", "loukas", "resistance", 1.0),
         "Loukas+ER": ("external", "loukas", "resistance", 0.5)}


def _ladder(tmp_path, name, floor, value, seeds=(0, 1, 2), field="test_deployed",
            drop=None):
    """A complete synthetic ladder at q = 0.8 and q = 0.01: ``value(arm, q,
    seed)`` gives each run's metric; ``drop`` removes one (arm, q, seed) run."""
    rungs = {0.8: round(floor + (1 - floor) * 0.8, 6), 0.01: round(floor + (1 - floor) * 0.01, 6)}
    journals: dict[str, list[dict]] = {}
    for arm, (group, matching, deletion, mix) in _ARMS.items():
        for q, b in rungs.items():
            for s in seeds:
                if drop == (arm, q, s):
                    continue
                journals.setdefault(group, []).append(
                    {"matching": matching, "deletion": deletion, "mix": mix, "seed": s,
                     "budget_ratio": b, "floor": floor, field: value(arm, q, s)})
    for group, rows in journals.items():
        _journal(tmp_path / f"{name}_{group}.jsonl", rows)
    for end, v in (("anchor", value("anchor", None, None)), ("edgeless", value("edgeless", None, None))):
        _journal(tmp_path / f"{name}_{end}.jsonl",
                 [{"seed": s, field: v + 0.001 * s} for s in seeds])
    return rungs


def _contraction_corner(arm, q, seed):
    """Contraction holds the anchor; deletion falls to the edgeless graph at
    q = 0.01; the mixture sits in between. Constant per-seed offsets, so every
    nonzero difference is exactly significant and every zero one exactly not."""
    base = 0.001 * (seed or 0)
    if arm == "anchor":
        return 0.80
    if arm == "edgeless":
        return 0.60
    if arm in ("ER", "Random"):
        return base + (0.80 if q == 0.8 else 0.62)
    if arm.endswith("+ER"):
        return base + (0.80 if q == 0.8 else 0.70)
    return base + 0.80


def test_small_ladder_holds_in_the_contraction_corner(tmp_path) -> None:
    from score_predictions import score_small_ladders

    _ladder(tmp_path, "amazon-photo", 0.959, _contraction_corner)

    v = score_small_ladders(tmp_path)["amazon-photo"]

    assert v["jc_not_below_er"] and v["mixture_not_above_jc"]
    assert v["jc_margin_near_floor"]                 # 18 points against half of 20
    assert v["tight_margin"] == pytest.approx(18.0)
    assert score_small_ladders(tmp_path)["cora"] is None


def test_small_ladder_names_the_rung_where_the_mixture_beats_contraction(tmp_path) -> None:
    from score_predictions import score_small_ladders

    def value(arm, q, seed):
        if arm == "JC+ER" and q == 0.8:
            return 0.001 * seed + 0.81                # one point above pure JC
        return _contraction_corner(arm, q, seed)

    rungs = _ladder(tmp_path, "pubmed", 0.991, value)

    v = score_small_ladders(tmp_path)["pubmed"]

    assert v["jc_not_below_er"] and not v["mixture_not_above_jc"]
    assert [b for b, _, _ in v["mixture_not_above_jc_misses"]] == [rungs[0.8]]


def test_small_ladder_where_the_graph_hurts_misses_the_jc_rule_and_skips_the_margin(
        tmp_path) -> None:
    """roman-empire's shape: deletion climbs toward an edgeless graph that beats
    the anchor, so JC is below ER and the graph's worth is negative."""
    from score_predictions import score_small_ladders

    def value(arm, q, seed):
        if arm == "anchor":
            return 0.46
        if arm == "edgeless":
            return 0.66
        if arm in ("ER", "Random"):
            return 0.001 * seed + (0.49 if q == 0.8 else 0.65)
        return 0.001 * seed + 0.46

    _ladder(tmp_path, "roman-empire", 0.9906, value)

    v = score_small_ladders(tmp_path)["roman-empire"]

    assert not v["jc_not_below_er"] and len(v["jc_not_below_er_misses"]) == 2
    assert v["jc_margin_near_floor"] is None         # the gap is under 3 points


def test_a_ladder_missing_one_run_is_not_scored(tmp_path) -> None:
    """A session stopped part-way must not read a missing cell as a miss."""
    from score_predictions import score_small_ladders

    _ladder(tmp_path, "cora", 0.9972, _contraction_corner, drop=("Ward4+ER", 0.01, 2))

    assert score_small_ladders(tmp_path)["cora"] is None


def test_tolokers_ladder_rules_in_auc_and_accuracy(tmp_path) -> None:
    """tolokers-deletion-not-below-edgeless against the edgeless graph,
    tolokers-er-beats-jc in ROC-AUC with its near-floor half in accuracy too,
    tolokers-mixture-not-above-er against pure ER."""
    from score_predictions import score_tolokers_ladder

    def value(arm, q, seed):
        if arm in ("anchor", "edgeless"):
            return 0.74
        if arm in ("ER", "Random", "JC+ER"):
            return 0.74 + 0.001 * seed
        return 0.74 + 0.001 * seed - (0.02 if q == 0.01 else 0.0)

    _ladder(tmp_path, "tolokers", 0.136, value, field="test_roc_auc")
    # both metrics on every row, as gnn.py writes them
    for path in tmp_path.glob("tolokers_*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        _journal(path, [{**r, "test_deployed": r["test_roc_auc"]} for r in rows])

    v = score_tolokers_ladder(tmp_path)

    assert v["deletion_not_below_edgeless"] and v["er_never_below_jc"]
    assert v["er_above_jc_near_floor"] and v["mixture_not_above_er"]
    assert [r["q"] for r in v["rungs"]] == pytest.approx([0.8, 0.01], abs=1e-5)


def _reddit2_er(tmp_path, losses, seeds=(0, 1, 2), skip=None):
    """Reddit2's ER arm at the ladder's seven rungs with the given loss per rung (in
    points, against an anchor of 94.80), and the anchor itself."""
    floor = 0.8337
    rows = []
    for q, loss in zip((0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0.01), losses):
        b = round(floor + (1 - floor) * q, 4)
        rows += [{"mix": 0.0, "deletion": "resistance", "matching": "random", "seed": s,
                  "budget_ratio": b, "floor": floor, "test_deployed": (94.80 + loss) / 100}
                 for s in seeds if (q, s) != skip]
    _journal(tmp_path / "reddit2_del_res.jsonl", rows)
    _journal(tmp_path / "reddit2_anchor.jsonl",
             [{"seed": s, "test_deployed": 0.9480} for s in seeds])


def test_absolute_edges_holds_on_the_absolute_reading(tmp_path) -> None:
    """Within 1 point at q >= 0.4, 1 to 5 below at q = 0.1, more than 10 below
    at q = 0.03; q = 0.2 and q = 0.01 carry no rule."""
    from score_predictions import score_reddit2_absolute_edges

    _reddit2_er(tmp_path, [-0.01, -0.05, -0.12, -3.0, -1.81, -15.1, -31.9])

    v = score_reddit2_absolute_edges(tmp_path)

    assert v["pass"]
    assert [r["q"] for r in v["rungs"]] == [0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0.01]
    assert v["rungs"][3]["pass"] is None and v["rungs"][6]["pass"] is None
    assert v["rungs"][5]["loss"] == pytest.approx(-15.1)


def test_absolute_edges_misses_on_the_relative_reading(tmp_path) -> None:
    from score_predictions import score_reddit2_absolute_edges

    _reddit2_er(tmp_path, [0.0, -0.03, 0.0, -0.09, -0.40, -1.37, -9.3])

    v = score_reddit2_absolute_edges(tmp_path)

    assert not v["pass"]
    assert [r["pass"] for r in v["rungs"]] == [True, True, True, None, False, False, None]


def test_absolute_edges_waits_for_every_rung_and_seed(tmp_path) -> None:
    from score_predictions import score_reddit2_absolute_edges

    _reddit2_er(tmp_path, [-0.01, -0.05, -0.12, -0.46, -1.81, -15.1, -31.9], skip=(0.03, 1))

    assert score_reddit2_absolute_edges(tmp_path) is None


def _reddit2_ladder(tmp_path, value=None, margin=None, drop=None):
    """A complete synthetic Reddit2 ladder, each pure-contraction row carrying a
    ``ceiling_train`` that puts its accuracy ``margin(arm)`` points below its
    bound ``ceiling_train - s`` (one point by default)."""
    from score_predictions import SLACK

    _ladder(tmp_path, "reddit2", 0.8337, value or _contraction_corner, drop=drop)
    names = {"algebraic_jc": "JC", "loukas": "Loukas", "ward": "Ward4"}
    for path in tmp_path.glob("reddit2_*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            if r.get("mix") == 1.0 and "matching" in r:
                gap = SLACK.get(r["matching"], 3.0) + (margin or (lambda a: 1.0))(
                    names.get(r["matching"]))
                r["ceiling_train"] = r["test_deployed"] + gap / 100
        _journal(path, rows)


def test_reddit2_ladder_holds_in_the_contraction_corner(tmp_path) -> None:
    """reddit2-fidelity-limited with every bound a point clear,
    reddit2-jc-beats-er with JC 18 points ahead at q = 0.01,
    reddit2-contraction-corner with the mixture below JC and deletion below
    contraction."""
    from score_predictions import score_reddit2_ladder

    _reddit2_ladder(tmp_path)

    v = score_reddit2_ladder(tmp_path)

    assert v["fidelity_limited_pass"] and v["jc_beats_er_pass"] and v["contraction_corner_pass"]
    fidelity = v["fidelity_limited"]
    assert len(fidelity) == 6                                # 3 arms x 2 rungs
    assert fidelity[0]["bound"] - fidelity[0]["accuracy"] == pytest.approx(1.0)
    assert [r["q"] for r in v["jc_beats_er"]] == [0.8, 0.01]
    assert v["jc_beats_er"][1]["diff"] == pytest.approx(18.0)
    assert len(v["deletion_below_contraction"]) == 8         # q = 0.01 only: 2 x 4


def test_reddit2_fidelity_rule_misses_on_one_arm_within_half_a_point(tmp_path) -> None:
    """Ward-4 0.3 below its bound is too close to call fidelity-limited."""
    from score_predictions import score_reddit2_ladder

    _reddit2_ladder(tmp_path, margin=lambda arm: 0.3 if arm == "Ward4" else 1.0)

    v = score_reddit2_ladder(tmp_path)

    assert not v["fidelity_limited_pass"]
    assert v["jc_beats_er_pass"] and v["contraction_corner_pass"]
    assert {r["arm"] for r in v["fidelity_limited"] if not r["pass"]} == {"Ward4"}


def test_reddit2_jc_and_corner_rules_miss_where_deletion_wins_near_the_floor(tmp_path) -> None:
    from score_predictions import score_reddit2_ladder

    def value(arm, q, seed):
        if arm in ("ER", "Random") and q == 0.01:
            return 0.001 * (seed or 0) + 0.85              # above every contraction arm
        return _contraction_corner(arm, q, seed)

    _reddit2_ladder(tmp_path, value)

    v = score_reddit2_ladder(tmp_path)

    assert not v["jc_beats_er_pass"] and not v["contraction_corner_pass"]
    assert v["fidelity_limited_pass"]


def test_reddit2_ladder_waits_for_every_run(tmp_path) -> None:
    from score_predictions import score_reddit2_ladder

    _reddit2_ladder(tmp_path, drop=("Loukas", 0.01, 1))

    assert score_reddit2_ladder(tmp_path) is None


def _flickr_ladder(tmp_path, value=None, slow=None):
    """A synthetic Flickr ladder: rungs placed above a MEASURED floor of 0.86
    recorded in a budget map, while every row's `floor` field holds the price's
    0.90, as `gnn.py --budget-map` writes them. Steps are timed so each arm
    lands on its target against the session's anchor, except ``slow`` (an arm
    name and a factor). Accuracies by default: the contraction corner on a
    graph worth 4 points."""
    measured, price = 0.86, 0.90
    bmap = tmp_path / "budget_map_flickr.json"
    bmap.write_text(json.dumps({"measured_floor": measured}))

    def corner(arm, q, seed):
        s = 0.001 * (seed or 0)
        if arm == "anchor":
            return 0.51
        if arm == "edgeless":
            return 0.47
        if arm in ("ER", "Random"):
            return s + (0.495 if q == 0.8 else 0.4705)
        if arm.endswith("+ER"):
            return s + (0.49 if q == 0.8 else 0.48)
        return s + (0.503 if arm == "Ward4" else 0.505)

    _ladder(tmp_path, "flickr", measured, value or corner)
    names = {v: k for k, v in _ARMS.items()}
    for path in tmp_path.glob("flickr_*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            r["session"] = "2026-10-20T01:30:00"
            if "budget_ratio" in r:
                arm = names.get((path.stem.split("flickr_")[1], r["matching"],
                                 r["deletion"], r["mix"]), "?")
                factor = slow[1] if slow and arm == slow[0] else 1.0
                r.update(floor=price, budget_map=str(bmap),
                         step_ms=20.0 * r["budget_ratio"] * factor)
        _journal(path, rows)
    for tag, stamp in (("start", "2026-10-20T01:10:00"), ("end", "2026-10-20T02:30:00")):
        _journal(tmp_path / f"flickr_session_20261020_0109_{tag}.jsonl",
                 [{"session": stamp, "budget_ratio": 1.0, "step_ms": 20.0},
                  {"session": stamp, "budget_ratio": None, "step_ms": 17.2}])


def test_a_mapped_ladder_is_placed_above_the_maps_measured_floor(tmp_path) -> None:
    """Read off the rows' own `floor` (the price's 0.90), both rungs would sit
    below it and label as q = 0.01; read off the map's measured 0.86 they are
    q = 0.8 and 0.01, as built."""
    import score_predictions
    score_predictions._measured_floor.cache_clear()
    _flickr_ladder(tmp_path)

    lad = score_predictions.ladder(tmp_path, "flickr", "test_deployed")

    assert [score_predictions._rung(lad["q"][b]) for b in lad["budgets"]] == [0.8, 0.01]


def test_flickr_holds_in_the_contraction_corner(tmp_path) -> None:
    import score_predictions
    score_predictions._measured_floor.cache_clear()
    _flickr_ladder(tmp_path)

    v = score_predictions.score_flickr_ladder(tmp_path)

    assert v["anchor_in_range"] and v["worth_in_range"] and v["worth"] == pytest.approx(4.0)
    assert v["jc_beats_er_pass"] and v["deletion_reaches_edgeless_pass"]
    assert v["mixture_not_above_jc_pass"] and v["deletion_below_contraction_pass"]
    assert v["ward_not_above_control_pass"] and v["runtime_on_target_pass"]
    assert max(r["worst"] for r in v["runtime_on_target"]) == pytest.approx(0.0)


def test_flickr_runtime_rule_misses_when_an_arm_runs_off_its_target(tmp_path) -> None:
    """Loukas timed 4% slow at every rung: 0.04 x 0.972 = 3.89 budget points over
    at the loosest target."""
    import score_predictions
    score_predictions._measured_floor.cache_clear()
    _flickr_ladder(tmp_path, slow=("Loukas", 1.04))

    v = score_predictions.score_flickr_ladder(tmp_path)

    assert not v["runtime_on_target_pass"] and v["jc_beats_er_pass"]
    assert max(r["worst"] for r in v["runtime_on_target"]) == pytest.approx(3.888, abs=0.001)


def test_flickr_edgeless_rule_misses_where_deletion_stays_above_the_edgeless_graph(
        tmp_path) -> None:
    import score_predictions
    score_predictions._measured_floor.cache_clear()

    def value(arm, q, seed):
        if arm in ("ER", "Random") and q == 0.01:
            return 0.001 * (seed or 0) + 0.49      # two points above edgeless
        return {"anchor": 0.51, "edgeless": 0.47}.get(arm, 0.001 * (seed or 0) + 0.505)

    _flickr_ladder(tmp_path, value)

    v = score_predictions.score_flickr_ladder(tmp_path)

    assert not v["deletion_reaches_edgeless_pass"]
