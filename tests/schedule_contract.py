"""The contract every merge schedule owes ``compress``.

Kept in one place because it belongs to the interface rather than to either
implementation: ``ContractionSchedule`` and the Loukas baseline are both bound
by it, and a contract asserted twice drifts.
"""

from __future__ import annotations


def assert_schedule_is_nested(schedule, num_nodes: int,
                              ks: tuple[int, ...] | None = None) -> None:
    """``k+1`` merges refine ``k`` merges, and both counts fall.

    This is what makes the budget search a bisection rather than a scan. If
    acceptance ever stopped depending only on merges already made, the saving
    would not be monotone in ``k`` and the solver would converge to a merge
    count whose achieved cost is not the budget it reports.

    ``ks`` defaults to a fixed small-``k`` probe that stays well inside a
    single-level schedule's first level for every fixture this suite uses --
    it does NOT by itself certify nestedness across a multilevel schedule's
    level boundary. A caller whose schedule can span multiple levels (the
    Loukas baseline) must pass ``ks`` explicitly with values that straddle a
    boundary it has independently confirmed crossing, or this only checks
    within-level nestedness.
    """
    if ks is None:
        ks = (0, 1, 3, 7, 15, num_nodes // 4)
    prev_assignment, prev_counts = None, None
    for k in ks:
        assignment = schedule.assignment(k)
        n_c, m_c = schedule.counts(k)
        assert int(assignment.max()) + 1 == n_c, (
            f"k={k}: assignment names {int(assignment.max()) + 1} clusters "
            f"but counts reports {n_c}")

        if prev_counts is not None:
            assert n_c <= prev_counts[0] and m_c <= prev_counts[1], (
                f"k={k}: counts rose from {prev_counts} to {(n_c, m_c)}")
            same_before = prev_assignment.unsqueeze(0) == prev_assignment.unsqueeze(1)
            same_after = assignment.unsqueeze(0) == assignment.unsqueeze(1)
            assert bool((same_before <= same_after).all()), (
                f"k={k}: merges were undone, so the family is not nested")
        prev_assignment, prev_counts = assignment, (n_c, m_c)
