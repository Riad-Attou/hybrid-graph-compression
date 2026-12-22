"""Correctness invariants for the reproduced external baselines.

A baseline that is quietly wrong is worse than no baseline: it produces a
number the thesis will compare itself against. Every test here is exact or
near-exact rather than a smoke test.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hgc.baselines import effective_resistance
from hgc.graphs import GENERATORS
from hgc.metrics import connectivity
from hgc.propagate import Graph
from schedule_contract import assert_schedule_is_nested


@pytest.fixture(params=sorted(GENERATORS))
def graph(request) -> Graph:
    g = GENERATORS[request.param](n=120, d=8, seed=3)
    g.validate()
    return g


def test_resistances_sum_to_nodes_minus_components(graph: Graph) -> None:
    """Foster's theorem: sum_e w_e R_eff(e) = n - c.

    Dimension-free, exact, and independent of the graph. It catches almost any
    error in the Laplacian, the projection onto the range, or the solve, and it
    does so without a reference implementation to disagree with.
    """
    res, info = effective_resistance(
        graph, dim=200, iters=2000, tol=1e-10,
        generator=torch.Generator().manual_seed(0))
    c = connectivity(graph.edge_index, graph.num_nodes)["components"]
    total = float(res.sum())
    assert total == pytest.approx(graph.num_nodes - c, rel=0.05), (
        f"Foster's theorem violated: {total} against {graph.num_nodes - c}, "
        f"solver residual {info['residual']:.2e}")

    # the same check as the solver reports it, so a sweep that journals only
    # `foster_ratio` is running this test on its own real graphs at no cost
    assert info["components"] == float(c)
    assert info["foster_ratio"] == pytest.approx(1.0, rel=0.05)
    assert info["foster_ratio"] == pytest.approx(total / (graph.num_nodes - c))


def test_resistance_of_every_tree_edge_is_one() -> None:
    """On a tree every edge is a bridge, so its resistance is exactly 1/w.

    An exact target that does not depend on the estimator's tolerance being
    generous.
    """
    # a path 0-1-2-3-4, stored row < col
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    g = Graph(edge_index, torch.randn(5, 4), 5)
    g.validate()

    res, _ = effective_resistance(g, dim=400, iters=2000, tol=1e-12,
                                  generator=torch.Generator().manual_seed(1))
    assert torch.allclose(res, torch.ones(4, dtype=torch.float64), rtol=0.10)


def test_jl_estimate_tracks_the_exact_pseudo_inverse() -> None:
    """Against a dense pinv on a graph small enough to invert exactly."""
    g = GENERATORS["sbm"](n=60, d=4, seed=7)
    g.validate()

    row, col = g.edge_index
    lap = torch.zeros(g.num_nodes, g.num_nodes, dtype=torch.float64)
    lap[row, col] = -1.0
    lap[col, row] = -1.0
    lap -= torch.diag(lap.sum(1))
    pinv = torch.linalg.pinv(lap)
    exact = torch.stack([pinv[u, u] + pinv[v, v] - 2 * pinv[u, v]
                         for u, v in g.edge_index.t().tolist()])

    res, _ = effective_resistance(g, dim=600, iters=3000, tol=1e-12,
                                  generator=torch.Generator().manual_seed(2))
    rel = (res - exact).abs() / exact.clamp_min(1e-12)
    assert float(rel.median()) < 0.15


def test_disconnected_graph_uses_nodes_minus_components() -> None:
    """Foster's theorem where the graph is disconnected BY CONSTRUCTION.

    The fixture-based test above draws every generator at n=120, d=8, seed=3,
    and every one of them happens to land on a single component -- so
    ``graph.num_nodes - c`` and ``graph.num_nodes - 1`` are the same number in
    every case that test actually runs, and a regression to a hardcoded
    ``n - 1`` would slip through unnoticed. This graph is two disjoint paths
    built explicitly, so ``c > 1`` is a property of the test, not of a
    generator seed that happens to fragment, and is asserted directly so it
    cannot silently regress to a connected graph either.
    """
    # two disjoint paths, 0-1-2 and 3-4-5, stored row < col
    edge_index = torch.tensor([[0, 1, 3, 4], [1, 2, 4, 5]])
    g = Graph(edge_index, torch.randn(6, 4), 6)
    g.validate()

    c = connectivity(g.edge_index, g.num_nodes)["components"]
    assert c > 1, "fixture must actually be disconnected"

    res, info = effective_resistance(
        g, dim=200, iters=2000, tol=1e-10,
        generator=torch.Generator().manual_seed(4))
    total = float(res.sum())
    assert total == pytest.approx(g.num_nodes - c, rel=0.05), (
        f"Foster's theorem violated: {total} against {g.num_nodes - c}, "
        f"solver residual {info['residual']:.2e}")

    # the reported ratio must divide by n - c, not by n - 1: this is the one
    # fixture where those differ, so it is the only place the distinction is
    # actually under test
    assert info["components"] == float(c) > 1.0
    assert info["foster_ratio"] == pytest.approx(1.0, rel=0.05)


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="reproduces a device-mismatch bug that only "
                           "surfaces when the scoring device differs from "
                           "the graph's own device")
def test_effective_resistance_runs_when_scored_on_a_different_device() -> None:
    """A GPU sweep scores a CPU-resident graph on ``cuda`` -- exactly this.

    Every other test here calls ``effective_resistance`` with ``device=None``,
    which resolves to ``g.edge_index.device``, always CPU for a CPU-built
    fixture graph -- so a scratch tensor inside ``_project_out_nullspace``
    that forgot its ``device=`` argument always happened to match by
    coincidence. `scripts/gnn.py` is the first caller to request scoring on a
    device other than the graph's own, and that is precisely when the mismatch
    used to raise ``RuntimeError: Expected all tensors to be on the same
    device``.
    """
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    g = Graph(edge_index, torch.randn(5, 4), 5)
    g.validate()

    res, info = effective_resistance(g, dim=16, iters=50, device="cuda",
                                     generator=torch.Generator().manual_seed(0))
    assert res.shape == (4,)
    assert bool(torch.isfinite(res).all())


def test_zero_edge_graph_returns_empty_with_full_diagnostics() -> None:
    """The m == 0 early return must keep its contract, not merely avoid a crash.

    Every downstream caller reads the diagnostics dict unconditionally (the
    brief calls out reporting the residual specifically), so an early return
    that drops a key would fail somewhere far from here and hard to trace back.
    """
    g = Graph(torch.zeros(2, 0, dtype=torch.int64), torch.randn(3, 4), 3)
    g.validate()

    res, info = effective_resistance(g, dim=50)
    assert res.shape == (0,)
    assert res.dtype == torch.float64
    assert set(info) == {"residual", "iterations", "dim", "components",
                         "foster_ratio"}
    assert info["residual"] == 0.0
    assert info["iterations"] == 0.0
    assert info["dim"] == 50.0


def test_resistance_deletion_keeps_bridges_and_hits_the_count(graph: Graph) -> None:
    """A high-resistance edge is a bridge and must survive; the count is exact.

    Resistance is the sampling weight for KEEPING an edge in Spielman and
    Srivastava, so it enters the registry as a deletion weight of ``1/R_eff``.
    Getting that inversion backwards produces a sparsifier that deletes bridges
    first, which is the failure this test exists to catch.
    """
    from hgc.reduce import DELETION_SCORES, sparsify

    assert "resistance" in DELETION_SCORES
    res = sparsify(graph, graph.num_edges // 2,
                   generator=torch.Generator().manual_seed(0),
                   deletion="resistance")
    assert res.graph.num_edges == graph.num_edges - graph.num_edges // 2

    # on a path graph every edge is a bridge and none should be preferred
    path = Graph(torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]), torch.randn(5, 4), 5)
    score, _ = DELETION_SCORES["resistance"](path, None)
    assert float(score.max() / score.min()) < 1.5


def test_resistance_keep_score_orders_a_true_bridge_above_dense_edges() -> None:
    """The path-graph check above cannot actually catch the inversion flipped.

    Every edge of a path is a bridge with the SAME resistance, so ``R_eff`` is
    a uniform vector there and ``1 / (w R_eff)`` is uniform too -- inverting a
    constant still looks constant, whether the code divides correctly or uses
    ``w R_eff`` directly as the deletion weight. That test exercises none of
    the sign of the inversion.

    Two dense clusters joined by a single bridge breaks the symmetry. The
    bridge has no parallel route at all, so its resistance is exactly ``1/w``
    (the same fact ``test_resistance_of_every_tree_edge_is_one`` checks for a
    tree). An edge inside a complete graph ``K_n`` has ``n - 2`` parallel
    two-hop routes and a resistance of ``2/n``: for ``K_5`` that is 0.4
    against the bridge's 1.0, a real gap rather than a near-tie.

    The score is a KEEP weight, ``w_e R_eff(e)`` --
    Spielman and Srivastava define their sampler on the keep side and
    :func:`hgc.reduce.sparsify` draws the survivors with it. So the bridge must
    come out comfortably ABOVE every intra-cluster edge. Returning the
    reciprocal would make the assertion run the other way; a reproduction that
    samples the complement of the published distribution is not the published
    method, however similar its ranking.
    """
    from hgc.reduce import DELETION_SCORES

    k = 5
    cluster_a = list(itertools.combinations(range(k), 2))
    cluster_b = list(itertools.combinations(range(k, 2 * k), 2))
    bridge = (k - 1, k)  # last node of A to first node of B; still row < col
    edges = cluster_a + cluster_b + [bridge]
    bridge_idx = len(edges) - 1

    row = torch.tensor([u for u, _ in edges], dtype=torch.int64)
    col = torch.tensor([v for _, v in edges], dtype=torch.int64)
    g = Graph(torch.stack([row, col]), torch.randn(2 * k, 4), 2 * k)
    g.validate()

    res, _ = effective_resistance(g, generator=torch.Generator().manual_seed(0))
    bridge_res, intra_res_max = float(res[bridge_idx]), float(res[:bridge_idx].max())
    assert bridge_res > intra_res_max, (
        f"the bridge's resistance {bridge_res} must exceed every intra-cluster "
        f"edge's {intra_res_max}: it has no parallel route at all")

    score, _ = DELETION_SCORES["resistance"](g, None)
    bridge_score = float(score[bridge_idx])
    intra_score_max = float(score[:bridge_idx].max())
    # the keep weight should put the bridge comfortably above every
    # intra-cluster score, not just marginally -- 1.33x gives headroom for JL
    # noise while still failing hard if the score is ever reciprocated again,
    # which would instead put the bridge well BELOW this threshold
    assert bridge_score > 1.33 * intra_score_max, (
        f"bridge keep score {bridge_score} is not comfortably above the "
        f"densest intra-cluster score {intra_score_max}; the resistance score "
        "may have been reciprocated back onto the deletion side")


def test_inverse_probability_reweighting_is_budget_neutral(graph: Graph) -> None:
    """Reweighting changes weights, never the stored edge count.

    If it changed the count the arm would no longer sit at its budget, and the
    comparison it exists to support would be uncontrolled.
    """
    from hgc import cost
    from hgc.reduce import compress

    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    plain = compress(graph, budget_ratio=0.6, mix=0.0, cost_fn=model,
                     generator=torch.Generator().manual_seed(4),
                     deletion="resistance", reweight="none")
    ht = compress(graph, budget_ratio=0.6, mix=0.0, cost_fn=model,
                  generator=torch.Generator().manual_seed(4),
                  deletion="resistance", reweight="inverse_prob")

    assert ht.graph.num_edges == plain.graph.num_edges
    assert ht.graph.num_nodes == plain.graph.num_nodes
    assert ht.graph.edge_weight is not None
    assert bool((ht.graph.edge_weight > 0).all())


def test_reweight_rejects_an_unknown_mode(graph: Graph) -> None:
    from hgc import cost
    from hgc.reduce import compress

    with pytest.raises(ValueError, match="reweight"):
        compress(graph, budget_ratio=0.6, mix=0.0, cost_fn=cost.M1_PROPOSAL,
                 reweight="whatever")


def test_local_variation_cost_is_zero_on_an_agreeing_pair() -> None:
    """A merge that moves no preserved vector costs nothing, exactly."""
    from hgc.baselines import local_variation_cost

    edge_index = torch.tensor([[0, 1, 0], [1, 2, 2]])
    g = Graph(edge_index, torch.randn(3, 4), 3)
    g.validate()

    subspace = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    cost = local_variation_cost(g, subspace)
    assert float(cost[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(cost[1]) > 0.0


def test_local_variation_cost_matches_the_closed_form() -> None:
    """Against the derivation stated in the docstring, term by term."""
    from hgc.baselines import local_variation_cost

    edge_index = torch.tensor([[0, 1], [1, 2]])
    g = Graph(edge_index, torch.randn(3, 2), 3)
    g.validate()
    subspace = torch.tensor([[1.0], [3.0], [7.0]], dtype=torch.float64)

    # degrees without self-loops: node 0 has 1, node 1 has 2, node 2 has 1
    expected0 = (1.0 - 3.0) ** 2 * (1 + 2 + 2 * 1) / 4
    expected1 = (3.0 - 7.0) ** 2 * (2 + 1 + 2 * 1) / 4
    cost = local_variation_cost(g, subspace)
    assert float(cost[0]) == pytest.approx(expected0)
    assert float(cost[1]) == pytest.approx(expected1)


def test_preserved_subspace_recovers_the_known_top_eigenvector(graph: Graph) -> None:
    """``S`` fixes ``sqrt(deg)``, so it must lie in the returned subspace.

    The sharpest available check that the eigensolve converged on the right end
    of the spectrum.
    """
    from hgc.baselines import preserved_subspace
    from hgc.propagate import degrees

    sub, residual = preserved_subspace(graph, k=8, iters=200)
    assert sub.shape == (graph.num_nodes, 8)

    target = degrees(graph).double()
    target = target.sqrt()
    target = target / torch.linalg.vector_norm(target)
    coeff = sub.T @ target
    assert float(torch.linalg.vector_norm(coeff)) == pytest.approx(1.0, abs=0.05), (
        f"sqrt(deg) is not in the preserved subspace; residual {residual:.2e}")


def test_preserved_subspace_clamps_k_to_what_lobpcg_can_supply() -> None:
    """A graph too small for the requested ``k`` degrades, it must not raise.

    ``torch.lobpcg`` requires roughly ``n >= 3k`` and raises ``ValueError``
    otherwise. A multilevel schedule calls ``preserved_subspace`` once per
    level on a progressively coarser graph, so it walks straight down through
    the range where the default ``k=40`` no longer fits -- this is that path,
    covered directly rather than only reached incidentally through a fixture
    that happens to be large enough.
    """
    from hgc.baselines import preserved_subspace

    # a 12-node path, row < col by construction; too small for k=40 (needs
    # n >= 120) but comfortably large enough for the clamped k = 12 // 3 = 4
    edge_index = torch.tensor([list(range(11)), list(range(1, 12))])
    g = Graph(edge_index, torch.randn(12, 3), 12)
    g.validate()

    sub, residual = preserved_subspace(g, k=40, iters=200)
    assert sub.shape == (12, 4), "k must clamp to n // 3, not raise"
    assert residual < 1.0


def test_local_variation_cost_on_a_zero_edge_graph_returns_empty() -> None:
    """The ``m == 0`` early return must keep its dtype and shape contract."""
    from hgc.baselines import local_variation_cost

    g = Graph(torch.zeros(2, 0, dtype=torch.int64), torch.randn(3, 4), 3)
    g.validate()

    subspace = torch.randn(3, 5, dtype=torch.float64)
    cost = local_variation_cost(g, subspace)
    assert cost.shape == (0,)
    assert cost.dtype == torch.float64


def test_loukas_schedule_is_nested_and_monotone(graph: Graph) -> None:
    """``k+1`` merges refine ``k`` merges, and both counts fall.

    THE invariant. ``compress`` bisects the merge count against achieved cost,
    which is only valid if the saving is monotone in ``k``. If this fails, every
    Loukas arm in the thesis sits at a budget it never actually reached.

    Shares its body with the check on ``ContractionSchedule`` -- the contract
    belongs to the schedule interface, not to either implementation, so both
    are held to one assertion.
    """
    from hgc.baselines import LoukasSchedule

    assert_schedule_is_nested(LoukasSchedule(graph, k=8), graph.num_nodes)


def test_loukas_crosses_a_level_boundary(graph: Graph) -> None:
    """More merges than one matching can supply must trigger a recompute.

    An edge-based level is a matching, so it caps at |V|/2 merges. Asking for
    more is what exercises the multilevel path, and a single-level
    implementation would silently stall instead.

    Driven through ``counts``, which advances the schedule as a side effect, so
    the test reads only the public surface.
    """
    from hgc.baselines import LoukasSchedule

    schedule = LoukasSchedule(graph, k=8)
    want = int(graph.num_nodes * 0.7)
    reached = graph.num_nodes - schedule.counts(want)[0]
    assert reached > graph.num_nodes // 2, (
        f"stalled at {reached} merges, so the second level never ran")
    assert len(schedule.level_residuals) >= 2

    # `assert_schedule_is_nested`'s own default k range tops out at
    # `num_nodes // 4`, which stays inside level 1 for every fixture this
    # module uses (level 1 caps at `num_nodes // 2` by the matching bound
    # above) -- so that default alone never exercises nestedness ACROSS a
    # level boundary, only within one. `num_nodes // 2` is a level's proven
    # upper bound regardless of fixture, so probing at and just past it, and
    # again at `want` (already shown above to need a second level), straddles
    # a real boundary on every generator, not just this one run's observed
    # count.
    assert_schedule_is_nested(
        schedule, graph.num_nodes,
        ks=(0, 1, 3, graph.num_nodes // 2, graph.num_nodes // 2 + 1, want))

    # levels=1 is the single-shot variant: valid, but capped at one matching
    single = LoukasSchedule(graph, k=8, levels=1)
    capped = graph.num_nodes - single.counts(want)[0]
    assert 0 < capped <= graph.num_nodes // 2
    assert len(single.level_residuals) == 1
    assert int(single.assignment(capped).max()) + 1 == single.counts(capped)[0]


def test_loukas_terminates_when_the_size_cap_blocks_every_further_merge(
        graph: Graph) -> None:
    """A level that queues a matching but can apply none of it must not loop.

    ``_build_level`` scores and queues a matching from the coarse graph's
    edges alone -- it has no notion of ``size_cap``. A cap of 2 lets every
    level-1 pair apply (each starts at size 1, so 1 + 1 == 2 is never over
    cap), but leaves every surviving cluster already AT the cap, so every
    pair level 2 queues gets rejected in ``_advance``. Keying termination off
    queue length alone rebuilds that identical doomed level forever: an
    earlier version of this method did exactly that, confirmed hanging under
    a wall-clock timeout on this fixture before the fix. Termination has to
    key off events actually applied instead.

    ``want`` is bounded at ``num_nodes // 2 + 1``, one past the largest
    matching any single level can ever supply (a level is a matching over at
    most ``num_nodes`` coarse nodes, so it caps at ``num_nodes // 2`` -- the
    same bound ``test_loukas_crosses_a_level_boundary`` uses). That value is
    provably enough to force entry into the doomed second level for every
    fixture, without asking this test to drive all the way to
    ``num_nodes - 1``.
    """
    from hgc.baselines import LoukasSchedule

    schedule = LoukasSchedule(graph, k=8, size_cap=2)
    want = graph.num_nodes // 2 + 1
    n_c, m_c = schedule.counts(want)
    reached = graph.num_nodes - n_c

    assert schedule.exhausted, "size_cap=2 must exhaust the schedule, not loop"
    assert 0 < reached < want, (
        f"reached {reached} merges against a request of {want}; the cap "
        "should have blocked further progress before the request was met")

    # a second, larger request after exhaustion must return the same result
    # rather than doing any further (doomed) rebuilding
    again = schedule.counts(graph.num_nodes - 1)
    assert again == (n_c, m_c), (
        "a request past exhaustion moved the count; exhaustion is not final")


def test_loukas_exhaustion_means_no_cap_legal_pair_remains() -> None:
    """``exhausted`` must mean no legal merge remains, not merely a blocked one.

    ``_build_level`` chooses its matching by cost alone, so without a
    cap-aware filter a cheap edge can consume a node that was the only route
    to a cap-satisfying pair elsewhere. That can leave a level's ENTIRE
    queued matching cap-illegal while a different pairing over the exact same
    coarse edges was legal, so ``exhausted`` would go true with a legal merge
    still on the table. That is worse than the hang the previous fix closed:
    ``_merges_for_saving`` trusts ``exhausted`` unconditionally and returns
    immediately, so ``compress`` would silently report a coarsening short of
    the requested budget, with no error and no test failure anywhere.

    ``sbm`` at ``size_cap=4`` is a demonstrated case of the gap, confirmed by
    reverting only the cap-aware filter: pre-fix it reports
    ``exhausted=True`` at 38 clusters while a surviving size-3 cluster and a
    surviving size-1 cluster share an edge and combine to exactly the cap.
    ``size_cap=2`` (the other schedule-level test in this module) cannot
    distinguish true from false exhaustion at all: every surviving cluster
    after level 1 is uniformly size 2, so every possible pairing is equally
    blocked and the two notions of exhaustion always coincide there. Hence a
    second, separate test rather than reusing that one's cap.
    """
    from hgc.baselines import LoukasSchedule

    g = GENERATORS["sbm"](n=120, d=8, seed=3)
    g.validate()

    schedule = LoukasSchedule(g, k=8, size_cap=4)
    red = schedule.reduction(g.num_nodes - 1)
    assert schedule.exhausted

    sizes = torch.bincount(red.assignment, minlength=red.graph.num_nodes)
    row, col = red.graph.edge_index
    combined = sizes[row] + sizes[col]
    assert bool((combined > schedule.size_cap).all()), (
        f"a surviving coarse edge joins two clusters totalling "
        f"{int(combined.min())} against a cap of {schedule.size_cap}: a "
        "legal merge was left on the table after exhaustion")


def test_an_exhausted_schedule_still_contracts_on_reuse(graph: Graph) -> None:
    """Reusing an exhausted schedule must not collapse contraction to one merge.

    One schedule is deliberately shared across every budget, mix and deletion
    strategy of a matching -- that is the whole point of extracting it. So the
    SECOND caller routinely meets a schedule that has already run out of new
    events, and the events it already produced are exactly as usable as they
    were the first time.

    A ``_merges_for_saving`` that checks ``schedule.exhausted`` at the top of
    its doubling loop returns ``hi``, which on the first iteration is one. The
    arm then has deletion close the entire budget while still being journalled
    at its requested ``mix``, with a cluster-constant ceiling of exactly 1.0000
    because nothing is merged -- indistinguishable from a genuine result unless
    someone reads ``num_contractions``. Observed with that check on Reddit's
    runtime budget: 168 226 contractions on the first pass, 1 on the second.

    ``levels=1`` is the cheap way to reach exhaustion deterministically: a
    single edge-based level is one matching, and it is spent as soon as the
    budget search asks for more than it holds.
    """
    from hgc import cost
    from hgc.baselines import LoukasSchedule
    from hgc.reduce import compress

    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    schedule = LoukasSchedule(graph, k=8, levels=1)

    first = compress(graph, budget_ratio=0.7, mix=1.0, cost_fn=model,
                     generator=torch.Generator().manual_seed(0),
                     schedule=schedule)

    # Exhaust it the way the budget search does when a tighter rung asks for
    # more merges than the level holds. Driven explicitly rather than left to
    # the first `compress` above, because whether THAT overruns the level
    # depends on the fixture -- on a ring, budget 0.7 is met well inside one
    # matching. The scenario under test is a schedule that is spent by the time
    # the next arm reuses it, however it got that way.
    schedule.counts(graph.num_nodes - 1)
    assert schedule.exhausted, "levels=1 must exhaust once the search overruns it"

    second = compress(graph, budget_ratio=0.7, mix=1.0, cost_fn=model,
                      generator=torch.Generator().manual_seed(0),
                      schedule=schedule)

    assert second.num_contractions == first.num_contractions, (
        f"reuse of an exhausted schedule contracted {second.num_contractions} "
        f"against {first.num_contractions} on the first pass; the recorded "
        "events were discarded and deletion silently took over the arm")
    assert second.num_contractions > 1
    assert second.graph.num_nodes == first.graph.num_nodes


def test_loukas_drives_compress_to_its_budget(graph: Graph) -> None:
    """The whole point: an external coarsener at a matched achieved cost."""
    from hgc import cost
    from hgc.baselines import LoukasSchedule
    from hgc.reduce import compress

    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    c0 = model(graph.num_nodes, graph.num_edges, graph.dim)
    red = compress(graph, budget_ratio=0.7, mix=1.0, cost_fn=model,
                   generator=torch.Generator().manual_seed(0),
                   schedule=LoukasSchedule(graph, k=8))
    achieved = model(red.graph.num_nodes, red.graph.num_edges, graph.dim) / c0
    assert red.reached
    assert achieved == pytest.approx(0.7, abs=0.05)


# ── the matched-structure contraction control ───────────────────────────────
#
# A claim that a merge CRITERION is doing work needs a control with no
# criterion at all. The deletion side has a matched-cost random control and it
# is load-bearing -- it is what established that Gumbel top-k beats
# deterministic top-k. This is the contraction side's.
#
# A flat random ORDER is not that control. `matching_order(strategy="random")`
# feeds a random edge order to the flat greedy union-find, where one node can
# absorb an unbounded number of neighbours in a single pass, so it produces a
# different cluster-size distribution from the level-structured arms it would
# be controlling, and a "matched" control that is not matched answers nothing.
# Reusing the level structure makes the size profile match by construction.


def test_a_random_matching_level_merges_each_node_at_most_once(
        graph: Graph) -> None:
    """One level is a MATCHING, so nothing can exceed size 2 inside it.

    This is the structural property the control exists to inherit, and the one
    a flat random order does not have: there, a single node can absorb many
    neighbours in one pass. Driven past what one level can supply so the bound
    is tested against a level that actually ran out, not against an early stop.
    """
    from hgc.baselines import RandomMatchingSchedule

    schedule = RandomMatchingSchedule(
        graph, levels=1, generator=torch.Generator().manual_seed(0))
    assignment = schedule.assignment(graph.num_nodes - 1)
    sizes = torch.bincount(assignment)

    assert int(sizes.max()) <= 2, (
        f"one level produced a cluster of {int(sizes.max())} nodes, so the "
        "level is not a matching")
    assert int(sizes.max()) == 2, "no merge happened at all"


def test_random_matching_cluster_size_doubles_at_most_once_per_level(
        graph: Graph) -> None:
    """Two levels bound a cluster at 4, and the second level must have run.

    The bound alone would pass on a schedule that silently stopped after one
    level, so the test also requires a cluster the first level could not have
    built. Together they say the level structure is real: sizes grow by
    doubling, which is what makes this control's size profile comparable with
    the Loukas arm's rather than merely similar.
    """
    from hgc.baselines import RandomMatchingSchedule

    schedule = RandomMatchingSchedule(
        graph, levels=2, generator=torch.Generator().manual_seed(0))
    sizes = torch.bincount(schedule.assignment(graph.num_nodes - 1))

    assert int(sizes.max()) <= 4, (
        f"two levels produced a cluster of {int(sizes.max())} nodes")
    assert int(sizes.max()) > 2, "the second level never ran"


def test_random_matching_terminates_when_the_cap_blocks_every_merge(
        graph: Graph) -> None:
    """The same doomed-level hang the Loukas schedule had, on this schedule.

    A cap of 2 lets every level-1 pair apply and then leaves every surviving
    cluster at the cap, so level 2 queues a matching of which nothing can be
    applied. Keying termination off queue length rebuilds that level forever.
    Asserted here rather than assumed to be inherited, because the level loop
    is this class's own code.
    """
    from hgc.baselines import RandomMatchingSchedule

    schedule = RandomMatchingSchedule(
        graph, size_cap=2, generator=torch.Generator().manual_seed(0))
    want = graph.num_nodes // 2 + 1
    n_c, _ = schedule.counts(want)
    reached = graph.num_nodes - n_c

    assert schedule.exhausted, "size_cap=2 must exhaust the schedule, not loop"
    assert 0 < reached < want


def test_random_matching_is_reproducible_and_actually_random(
        graph: Graph) -> None:
    """Same seed, same partition; different seed, different partition.

    A control whose draw cannot be reproduced cannot be tabulated against the
    arm it controls, and a control that does not vary with its seed is not a
    control -- it is some other fixed criterion. This study has already spent
    two hours producing a byte-identical duplicate of a baseline because a
    parameter never reached the scorer, so both halves are checked.
    """
    from hgc.baselines import RandomMatchingSchedule

    k = graph.num_nodes // 4

    def partition(seed: int):
        return RandomMatchingSchedule(
            graph, generator=torch.Generator().manual_seed(seed)).assignment(k)

    assert torch.equal(partition(0), partition(0))
    assert not torch.equal(partition(0), partition(1)), (
        "two seeds gave the identical partition: the generator is not "
        "reaching the matching")


def test_random_matching_schedule_is_nested(graph: Graph) -> None:
    """``compress`` bisects over this schedule too, so it owes the contract.

    ``ks`` straddles the first level boundary explicitly: a level supplies at
    most ``num_nodes // 2`` merges, so a probe past that point is the only one
    that checks nestedness ACROSS levels, which is where a level-structured
    schedule could break it.
    """
    from hgc.baselines import RandomMatchingSchedule

    schedule = RandomMatchingSchedule(
        graph, generator=torch.Generator().manual_seed(0))
    half = graph.num_nodes // 2
    assert_schedule_is_nested(
        schedule, graph.num_nodes, ks=(0, 1, 3, 7, 15, half, half + 5))


# ── heavy-edge and algebraic-distance coarsening ────────────────────────────
#
# The two proximity-matching coarseners of Loukas's reference library, the ones
# behind the standard coarsening-for-GNN table of Huang et al. (KDD 2021).
# Reproduced against graph-coarsening commit 1d7aad0: `get_proximity_measure`
# for the scores, `generate_test_vectors(method="JC")` for the relaxation, and
# `matching_greedy` (largest proximity first) for acceptance, which is the
# shared `_LevelSchedule` machinery here.


def _weighted_path() -> Graph:
    """0-1-2-3-4-5 with weights 5, 1, 5, 1, 5: heavy edges alternate."""
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    return Graph(edge_index, torch.zeros(6, 2), 6,
                 torch.tensor([5.0, 1.0, 5.0, 1.0, 5.0]))


def test_heavy_edge_proximity_matches_the_reference_formula() -> None:
    """``w_e / max(wmax_u, wmax_v)``, with ``wmax`` the heaviest incident edge.

    Checked on a weighted graph with every weight distinct, where an off-by-one
    in which endpoint's maximum is taken would change the value. The ``1e-5``
    is the reference's own guard, kept so the scores agree exactly.
    """
    from hgc.baselines import heavy_edge_proximity

    g = Graph(torch.tensor([[0, 0, 1, 2], [1, 2, 3, 3]]), torch.zeros(4, 2), 4,
              torch.tensor([2.0, 3.0, 7.0, 1.0]))
    w = [2.0, 3.0, 7.0, 1.0]
    wmax = [3.0, 7.0, 3.0, 7.0]                      # heaviest edge at each node
    ends = [(0, 1), (0, 2), (1, 3), (2, 3)]
    want = [w[e] / max(wmax[u] + 1e-5, wmax[v] + 1e-5)
            for e, (u, v) in enumerate(ends)]
    got = heavy_edge_proximity(g)
    assert got.tolist() == pytest.approx(want, rel=1e-12)


def test_heavy_edge_matches_the_heavy_edges_first() -> None:
    """On the alternating path the matching is exactly the three weight-5 edges.

    The light edges score 1/5 against the heavy ones' ~1, so greedy acceptance
    by descending proximity must take all three heavy edges and none of the
    light ones -- a matching an ascending sort, the classic slip here, would
    invert.
    """
    from hgc.baselines import HeavyEdgeSchedule

    schedule = HeavyEdgeSchedule(_weighted_path(), levels=1,
                                 generator=torch.Generator().manual_seed(0))
    assignment = schedule.assignment(3)
    pairs = {tuple(sorted(int(v) for v in (assignment == c).nonzero().flatten()))
             for c in range(int(assignment.max()) + 1)}
    assert pairs == {(0, 1), (2, 3), (4, 5)}


def test_heavy_edge_on_an_unweighted_graph_scores_every_edge_alike(
        graph: Graph) -> None:
    """At level 1 of an unweighted graph heavy-edge carries no information.

    Every edge weighs one and every node's heaviest edge weighs one, so every
    proximity is identical and the first level is decided by tie-breaking
    alone. That is a property of the published method, not of this code, and it
    is recorded here because it decides how the arm must be read: its first
    level IS a random matching, and it differs from the random-matching control
    only from level 2, where merged edges carry summed weight.
    """
    from hgc.baselines import heavy_edge_proximity

    got = heavy_edge_proximity(graph)
    assert torch.allclose(got, got[0].expand_as(got))


def test_algebraic_distance_matches_the_reference_relaxation(graph: Graph) -> None:
    """Twenty damped Jacobi sweeps, then the largest squared gap over vectors.

    The reference relaxes ``x <- x/2 + (D^-1 W x)/2`` from Gaussian vectors and
    scores an edge by ``min_k 1 / max((x_k(u) - x_k(v))^2, 1e-6)``. Ordering by
    that is ordering by ``max_k (x_k(u) - x_k(v))^2`` ascending, which is what
    this returns. Rebuilt densely here from the same starting vectors, so the
    blocked scatter implementation is checked against the textbook one.
    """
    from hgc.baselines import algebraic_distance

    n = graph.num_nodes
    init = torch.randn(n, 4, generator=torch.Generator().manual_seed(0),
                       dtype=torch.float64)
    got = algebraic_distance(graph, vectors=4, iterations=20, init=init)

    w = torch.zeros(n, n, dtype=torch.float64)
    row, col = graph.edge_index
    w[row, col] = 1.0
    w[col, row] = 1.0
    deg = w.sum(1)
    jacobi = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg)).unsqueeze(1) * w
    x = init.clone()
    for _ in range(20):
        x = 0.5 * x + 0.5 * (jacobi @ x)
    want = ((x[row] - x[col]) ** 2).max(1).values
    assert torch.allclose(got, want, rtol=1e-10, atol=1e-14)


def test_algebraic_distance_floor_reproduces_the_reference_ties() -> None:
    """With the reference's ``1e-6`` floor, every gap below it ties.

    The floor is kept as an option because it is what the published code does,
    and off by default because it is scale-dependent: the test vectors start at
    ``1/sqrt(N)``, so on a large graph most relaxed gaps fall under it and the
    order degenerates to tie-breaking. This pins the option's meaning.
    """
    from hgc.baselines import algebraic_distance

    g = GENERATORS["sbm"](n=120, d=8, seed=3)
    raw = algebraic_distance(g, generator=torch.Generator().manual_seed(0))
    floored = algebraic_distance(g, generator=torch.Generator().manual_seed(0),
                                 floor=1e-6)
    assert torch.equal(floored, raw.clamp_min(1e-6))


@pytest.mark.parametrize("name", ["heavy_edge", "algebraic_jc"])
def test_proximity_schedules_are_nested_across_levels(graph: Graph,
                                                      name: str) -> None:
    """``compress`` bisects over these too, so they owe the contract.

    ``ks`` straddles the first level boundary: a level supplies at most
    ``num_nodes // 2`` merges.
    """
    from hgc.baselines import AlgebraicJCSchedule, HeavyEdgeSchedule

    cls = HeavyEdgeSchedule if name == "heavy_edge" else AlgebraicJCSchedule
    schedule = cls(graph, generator=torch.Generator().manual_seed(0))
    half = graph.num_nodes // 2
    assert_schedule_is_nested(
        schedule, graph.num_nodes, ks=(0, 1, 3, 7, 15, half, half + 5))
    assert schedule.levels_built >= 2


@pytest.mark.parametrize("name", ["heavy_edge", "algebraic_jc"])
def test_proximity_levels_are_matchings(graph: Graph, name: str) -> None:
    """One level caps a cluster at 2, two levels at 4, and both levels ran."""
    from hgc.baselines import AlgebraicJCSchedule, HeavyEdgeSchedule

    cls = HeavyEdgeSchedule if name == "heavy_edge" else AlgebraicJCSchedule
    for levels, bound in ((1, 2), (2, 4)):
        schedule = cls(graph, levels=levels,
                       generator=torch.Generator().manual_seed(0))
        sizes = torch.bincount(schedule.assignment(graph.num_nodes - 1))
        assert int(sizes.max()) <= bound
        assert int(sizes.max()) > bound // 2, f"level {levels} never ran"


@pytest.mark.parametrize("name", ["heavy_edge", "algebraic_jc"])
def test_proximity_schedules_terminate_when_the_cap_blocks_every_merge(
        graph: Graph, name: str) -> None:
    """The doomed-level hang, asserted for these schedules too."""
    from hgc.baselines import AlgebraicJCSchedule, HeavyEdgeSchedule

    cls = HeavyEdgeSchedule if name == "heavy_edge" else AlgebraicJCSchedule
    schedule = cls(graph, size_cap=2, generator=torch.Generator().manual_seed(0))
    want = graph.num_nodes // 2 + 1
    n_c, _ = schedule.counts(want)
    assert schedule.exhausted
    assert 0 < graph.num_nodes - n_c < want


@pytest.mark.parametrize("name", ["heavy_edge", "algebraic_jc"])
def test_proximity_schedules_are_reproducible_and_reach_the_generator(
        graph: Graph, name: str) -> None:
    """Same seed, same partition; different seed, different partition.

    Heavy-edge's first level is all ties on these unweighted fixtures, and
    algebraic distance draws its test vectors, so for both the seed must reach
    the matching -- a parameter that never reaches the scorer is
    indistinguishable from a null result.
    """
    from hgc.baselines import AlgebraicJCSchedule, HeavyEdgeSchedule

    cls = HeavyEdgeSchedule if name == "heavy_edge" else AlgebraicJCSchedule
    k = graph.num_nodes // 4

    def partition(seed: int):
        return cls(graph, generator=torch.Generator().manual_seed(seed)).assignment(k)

    assert torch.equal(partition(0), partition(0))
    assert not torch.equal(partition(0), partition(1))


@pytest.mark.parametrize("name", ["heavy_edge", "algebraic_jc"])
def test_proximity_schedules_drive_compress_to_their_budget(graph: Graph,
                                                            name: str) -> None:
    """An external coarsener at a matched achieved cost, as for Loukas."""
    from hgc import cost
    from hgc.baselines import AlgebraicJCSchedule, HeavyEdgeSchedule
    from hgc.reduce import compress

    cls = HeavyEdgeSchedule if name == "heavy_edge" else AlgebraicJCSchedule
    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    c0 = model(graph.num_nodes, graph.num_edges, graph.dim)
    red = compress(graph, budget_ratio=0.7, mix=1.0, cost_fn=model,
                   generator=torch.Generator().manual_seed(0),
                   schedule=cls(graph, generator=torch.Generator().manual_seed(0)))
    achieved = model(red.graph.num_nodes, red.graph.num_edges, graph.dim) / c0
    assert red.reached
    assert achieved == pytest.approx(0.7, abs=0.05)


def test_heavy_edge_first_level_is_the_random_matching_control(graph: Graph) -> None:
    """On an unweighted graph, heavy-edge's level 1 IS the random-matching draw.

    Every level-1 score is equal, so the order is the tie-break alone, and the
    tie-break is a ``randperm`` from the same generator the control draws its
    order from. At the same seed the two schedules are therefore identical,
    draw for draw, until a second level starts. Pinned because a table showing
    two identical columns would otherwise read as a bug -- and because it is
    the finding: at budgets one level can reach, the published heavy-edge
    method carries no information beyond a random matching.
    """
    from hgc.baselines import HeavyEdgeSchedule, RandomMatchingSchedule

    def assignment(cls, levels):
        return cls(graph, levels=levels,
                   generator=torch.Generator().manual_seed(1000)).assignment(
                       graph.num_nodes - 1)

    assert torch.equal(assignment(HeavyEdgeSchedule, 1),
                       assignment(RandomMatchingSchedule, 1))


# ── DSpar (degree-based effective-resistance approximation) ─────────────────
#
# Liu et al., TMLR 2023, checked against the official code
# (warai-0toko/DSpar_tmlr, commit 4b71f37, src/dspar/sparsification.py): keep
# probability proportional to 1/d_u + 1/d_v, with d the plain degree count of
# A -- no self-loop, edge weights ignored (PyG's `degree`).


def test_dspar_keep_score_matches_the_published_formula() -> None:
    """``1/d_u + 1/d_v`` on counts, whatever the edge weights say."""
    from hgc.baselines import dspar_keep_score

    # star centre 0 with leaves 1..3, plus a pendant edge 3-4; weights are
    # deliberately uneven and must not enter the degree
    g = Graph(torch.tensor([[0, 0, 0, 3], [1, 2, 3, 4]]), torch.zeros(5, 2), 5,
              torch.tensor([5.0, 0.1, 2.0, 7.0]))
    deg = [3, 1, 1, 2, 1]
    want = [1 / deg[u] + 1 / deg[v] for u, v in [(0, 1), (0, 2), (0, 3), (3, 4)]]
    score, info = dspar_keep_score(g)
    assert score.tolist() == pytest.approx(want, rel=1e-12)
    assert isinstance(info, dict)


def test_dspar_is_keep_weighted_and_registered() -> None:
    """Published on the keep side, so it must be sampled on the keep side."""
    from hgc.reduce import DELETION_SCORES, KEEP_WEIGHTED

    assert "dspar" in DELETION_SCORES
    assert "dspar" in KEEP_WEIGHTED


def test_dspar_keeps_low_degree_edges_more_often(graph: Graph) -> None:
    """Keep weight falls with endpoint degree, so over many draws the edges
    between low-degree nodes survive more often than those between hubs --
    the direction that separates DSpar from a random control."""
    from hgc.baselines import dspar_keep_score
    from hgc.reduce import sparsify

    score, _ = dspar_keep_score(graph)
    lo = score >= score.quantile(0.75)
    hi = score <= score.quantile(0.25)
    if not bool(lo.any() and hi.any()) or bool((score.max() - score.min()) < 1e-9):
        pytest.skip("regular graph: every edge scores alike")
    kept = torch.zeros(graph.num_edges)
    trials = 60
    q = graph.num_edges // 2
    for t in range(trials):
        res = sparsify(graph, graph.num_edges - q, deletion="dspar",
                       generator=torch.Generator().manual_seed(t))
        survivors = {tuple(e) for e in res.graph.edge_index.t().tolist()}
        kept += torch.tensor([tuple(e) in survivors
                              for e in graph.edge_index.t().tolist()], dtype=torch.float)
    assert float(kept[lo].mean()) > float(kept[hi].mean())


def test_dspar_hits_the_edge_count_and_reports_keep_probabilities(graph: Graph) -> None:
    """Fixed-size draw, so the budget contract holds exactly, and the keep
    probabilities the Horvitz-Thompson repair divides by are reported."""
    from hgc.reduce import sparsify

    n_del = graph.num_edges // 3
    res = sparsify(graph, n_del, deletion="dspar",
                   generator=torch.Generator().manual_seed(0))
    assert res.num_deleted == n_del
    assert res.graph.num_edges == graph.num_edges - n_del
    assert res.keep_prob is not None and res.keep_prob.numel() == res.graph.num_edges
    assert bool(((res.keep_prob > 0) & (res.keep_prob <= 1)).all())
