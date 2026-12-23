"""Correctness invariants for the compression pipeline.

These are not smoke tests. Each one caught a real bug in the interactive
sandbox that this package reimplements, and between them they pin down the
normalisation, the coarsening algebra, the restriction operator and the
budget accounting. If one fails, a number in the thesis is wrong.
"""

from __future__ import annotations

import math

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hgc import cost, memory, metrics
from hgc.graphs import GENERATORS, barbell, stochastic_block
from hgc.propagate import (
    Graph, degree_scale, degrees, lift, lift_degree, normalised_adjacency,
    propagate, restrict_degree,
)
from hgc.reduce import compress, contract, contraction_schedule, edgeless

TOL = 1e-9


@pytest.fixture(params=sorted(GENERATORS))
def graph(request) -> Graph:
    g = GENERATORS[request.param](n=120, d=8, seed=3)
    g.validate()
    return g


# ── the propagation operator ────────────────────────────────────────────────


def test_sqrt_degree_is_a_unit_eigenvector(graph: Graph) -> None:
    """S @ sqrt(deg) == sqrt(deg).

    The sharpest single check that ``D^-1/2 (A+I) D^-1/2`` is built correctly.
    Any error in the self-loop, the degree, or the symmetry breaks it.
    """
    s = normalised_adjacency(graph)
    deg = torch.zeros(graph.num_nodes, dtype=graph.x.dtype)
    row, col = graph.edge_index
    w = torch.ones(graph.num_edges, dtype=graph.x.dtype)
    deg.index_add_(0, row, w).index_add_(0, col, w).add_(1.0)  # +1 self-loop

    v = deg.sqrt().unsqueeze(1)
    assert torch.allclose(torch.sparse.mm(s, v), v, rtol=1e-6, atol=1e-6)


def test_operator_is_symmetric(graph: Graph) -> None:
    """<Sx, y> == <x, Sy>."""
    s = normalised_adjacency(graph)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(graph.num_nodes, 1, generator=g, dtype=graph.x.dtype)
    y = torch.randn(graph.num_nodes, 1, generator=g, dtype=graph.x.dtype)
    left = float((torch.sparse.mm(s, x) * y).sum())
    right = float((x * torch.sparse.mm(s, y)).sum())
    assert math.isclose(left, right, rel_tol=1e-5, abs_tol=1e-6)


def test_propagation_is_non_expansive(graph: Graph) -> None:
    """Spectral radius 1, so repeated application never blows up."""
    s = normalised_adjacency(graph)
    hs = propagate(s, graph.x, 8)
    norms = [float(torch.linalg.matrix_norm(h)) for h in hs]
    for a, b in zip(norms, norms[1:]):
        assert b <= a + 1e-5


# ── the spectral tooling ────────────────────────────────────────────────────


def test_squared_singular_values_sum_to_frobenius(graph: Graph) -> None:
    """sum(sigma^2) == ||H||_F^2. Validates the Gram-based decomposition."""
    s = normalised_adjacency(graph)
    h = propagate(s, graph.x, 4)[-1]
    sigma = metrics.singular_values(h)
    lhs = float((sigma**2).sum())
    rhs = float(torch.linalg.matrix_norm(h) ** 2)
    assert math.isclose(lhs, rhs, rel_tol=1e-6)


def test_effective_rank_bounds(graph: Graph) -> None:
    """1 <= erank <= d, with equality at the extremes."""
    s = normalised_adjacency(graph)
    h = propagate(s, graph.x, 4)[-1]
    assert 1.0 - 1e-6 <= metrics.effective_rank(h) <= graph.dim + 1e-6

    flat = torch.eye(graph.dim).repeat(4, 1)          # equal singular values
    assert math.isclose(metrics.effective_rank(flat), graph.dim, rel_tol=1e-6)

    rank_one = torch.ones(50, graph.dim)              # total collapse
    assert math.isclose(metrics.effective_rank(rank_one), 1.0, rel_tol=1e-6)


# ── coarsening algebra ──────────────────────────────────────────────────────


def test_restriction_is_the_exact_member_mean(graph: Graph) -> None:
    """X_c = R X with R averaging."""
    red = contract(graph, num_merges=graph.num_nodes // 3)
    for c, members in enumerate(red.members):
        expected = graph.x[torch.tensor(members)].mean(0)
        assert torch.allclose(red.graph.x[c], expected, atol=1e-6)


def test_partition_is_valid(graph: Graph) -> None:
    """Every original node lands in exactly one supernode."""
    red = contract(graph, num_merges=graph.num_nodes // 3)
    seen = sorted(i for members in red.members for i in members)
    assert seen == list(range(graph.num_nodes))
    assert len(red.members) == red.graph.num_nodes


def test_coarse_weights_conserve_inter_cluster_edges(graph: Graph) -> None:
    """Total superedge weight == number of original edges crossing clusters.

    Guards ``A_c = Pi^T A Pi``: no edge may be dropped or double-counted when
    parallel edges are merged.
    """
    red = contract(graph, num_merges=graph.num_nodes // 3)
    a = red.assignment[graph.edge_index[0]]
    b = red.assignment[graph.edge_index[1]]
    crossing = int((a != b).sum())
    total_weight = float(red.graph.edge_weight.sum())
    assert math.isclose(total_weight, crossing, rel_tol=1e-9)


def test_no_self_loops_survive_contraction(graph: Graph) -> None:
    red = contract(graph, num_merges=graph.num_nodes // 3)
    if red.graph.num_edges:
        row, col = red.graph.edge_index
        assert bool((row != col).all())
        assert bool((row < col).all())


# ── the degree-consistent restriction/lifting pair ──────────────────────────


def _degree_pair(graph: Graph, merges: int):
    red = contract(graph, num_merges=merges)
    deg = degrees(graph)
    scale = degree_scale(red.assignment, deg, red.graph.num_nodes)
    return red, deg, scale


def test_degree_lifting_is_an_isometry(graph: Graph) -> None:
    """``||P h_c||_F == ||h_c||_F``.

    Each cluster's block of ``P`` is a unit vector by construction. Without
    this, lifting silently rescales the representation and every error measured
    in the original node space is read against the wrong norm.
    """
    red, _, scale = _degree_pair(graph, graph.num_nodes // 3)
    g = torch.Generator().manual_seed(0)
    h_c = torch.randn(red.graph.num_nodes, 5, generator=g, dtype=graph.x.dtype)

    lifted = lift_degree(h_c, red.assignment, scale)
    assert math.isclose(float(torch.linalg.matrix_norm(lifted)),
                        float(torch.linalg.matrix_norm(h_c)), rel_tol=1e-5)


def test_degree_restriction_is_the_adjoint_of_lifting(graph: Graph) -> None:
    """``<P a, b> == <a, R b>``. R and P are a genuine transpose pair here."""
    red, _, scale = _degree_pair(graph, graph.num_nodes // 3)
    g = torch.Generator().manual_seed(1)
    a = torch.randn(red.graph.num_nodes, 3, generator=g, dtype=graph.x.dtype)
    b = torch.randn(graph.num_nodes, 3, generator=g, dtype=graph.x.dtype)

    left = float((lift_degree(a, red.assignment, scale) * b).sum())
    right = float((a * restrict_degree(b, red.assignment, scale,
                                       red.graph.num_nodes)).sum())
    assert math.isclose(left, right, rel_tol=1e-4, abs_tol=1e-5)


def test_degree_pair_preserves_the_propagation_fixed_point(graph: Graph) -> None:
    """``P R sqrt(deg) == sqrt(deg)``, exactly.

    THE reason this pair exists. ``sqrt(deg)`` is the eigenvector of ``S`` with
    eigenvalue 1, so it is what every representation relaxes toward with depth.
    A restriction/lifting pair that does not reproduce it accumulates error
    with depth no matter how good the coarsening is. The averaging/broadcast
    pair fails this, which is why it is only a baseline.
    """
    red, deg, scale = _degree_pair(graph, graph.num_nodes // 3)
    v = deg.sqrt().unsqueeze(1)

    round_trip = lift_degree(
        restrict_degree(v, red.assignment, scale, red.graph.num_nodes),
        red.assignment, scale)
    assert torch.allclose(round_trip, v, rtol=1e-5, atol=1e-6)

    # and the averaging/broadcast pair does not, whenever anything merged
    if red.graph.num_nodes < graph.num_nodes:
        n_c = red.graph.num_nodes
        counts = torch.zeros(n_c, dtype=graph.x.dtype).index_add_(
            0, red.assignment, torch.ones(graph.num_nodes, dtype=graph.x.dtype))
        mean = torch.zeros(n_c, 1, dtype=graph.x.dtype).index_add_(
            0, red.assignment, v) / counts.unsqueeze(1)
        assert not torch.allclose(lift(mean, red.assignment), v,
                                  rtol=1e-3, atol=1e-4)


def test_degree_pair_is_the_identity_on_a_trivial_partition(graph: Graph) -> None:
    """No merges means both operators must vanish into the identity."""
    red, deg, scale = _degree_pair(graph, 0)
    assert red.graph.num_nodes == graph.num_nodes
    assert torch.allclose(scale, torch.ones_like(scale), atol=1e-6)
    assert torch.allclose(
        lift_degree(graph.x, red.assignment, scale), graph.x, atol=1e-6)


# ── purity-aware matching ───────────────────────────────────────────────────


def test_impurity_increase_is_the_exact_ceiling_loss(graph: Graph) -> None:
    """It equals the accuracy the merge destroys, computed directly.

    A merged cluster carries one prediction for all members, so its best
    possible contribution is its largest class mass. The score has to be that
    exact quantity, not a proxy, because on an easy task it is what decides the
    family comparison outright.
    """
    from hgc.reduce import impurity_increase

    n, n_classes = graph.num_nodes, 4
    y = torch.randint(0, n_classes, (n,), generator=torch.Generator().manual_seed(0))
    onehot = torch.zeros(n, n_classes)
    onehot[torch.arange(n), y] = 1.0

    inc = impurity_increase(onehot, graph.edge_index)
    for e, (u, v) in enumerate(graph.edge_index.t().tolist()):
        # merging a pair costs one correct prediction iff the labels differ
        assert math.isclose(float(inc[e]), 0.0 if y[u] == y[v] else 1.0, abs_tol=1e-6)


def test_impurity_increase_is_non_negative_and_zero_on_agreement(graph: Graph) -> None:
    """Never negative, and exactly zero when both endpoints already agree."""
    from hgc.reduce import impurity_increase

    n, k = graph.num_nodes, 5
    g = torch.Generator().manual_seed(1)
    post = torch.rand(n, k, generator=g)
    post = post / post.sum(1, keepdim=True)
    assert bool((impurity_increase(post, graph.edge_index) >= -1e-9).all())

    same = torch.zeros(n, k)
    same[:, 2] = 1.0                       # every node the same certain class
    assert float(impurity_increase(same, graph.edge_index).abs().max()) < 1e-6


def test_purity_weight_shifts_merges_toward_agreeing_pairs(graph: Graph) -> None:
    """The point of the option: raise the achievable ceiling at equal cost.

    Same budget, same stored counts, only the merge ORDER changes -- so this is
    budget-neutral and any ceiling gain is free.
    """
    from hgc.reduce import contraction_schedule

    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    n, k = graph.num_nodes, 4
    y = torch.randint(0, k, (n,), generator=torch.Generator().manual_seed(2))
    onehot = torch.zeros(n, k)
    onehot[torch.arange(n), y] = 1.0

    def ceiling(weight: float) -> float:
        sched = contraction_schedule(
            graph, generator=torch.Generator().manual_seed(0), matching="cost",
            cost_fn=model, quotient="mass", posterior=onehot,
            impurity_weight=weight)
        red = sched.reduction(n // 4)
        counts = torch.zeros(red.graph.num_nodes, k).index_put_(
            (red.assignment, y), torch.ones(n), accumulate=True)
        return float(counts.max(1).values.sum()) / n

    blind, aware = ceiling(0.0), ceiling(50.0)
    assert aware >= blind - 1e-9, f"purity weight lowered the ceiling: {aware} < {blind}"


# ── degree-preserving reweighting ───────────────────────────────────────────


def test_reweighting_is_budget_neutral(graph: Graph) -> None:
    """It changes weights, never the stored edge count -- so cost is identical.

    If this ever failed, a reweighted arm would be competing at a different
    budget from the one it was matched at, which is the exact failure the whole
    methodology exists to prevent.
    """
    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    plain = compress(graph, budget_ratio=0.7, mix=0.0, cost_fn=model,
                     generator=torch.Generator().manual_seed(0))
    rw = compress(graph, budget_ratio=0.7, mix=0.0, cost_fn=model,
                  generator=torch.Generator().manual_seed(0), reweight="degree")

    assert rw.graph.num_edges == plain.graph.num_edges
    assert rw.graph.num_nodes == plain.graph.num_nodes
    assert torch.equal(rw.graph.edge_index, plain.graph.edge_index)
    assert math.isclose(model(rw.graph.num_nodes, rw.graph.num_edges, graph.dim),
                        model(plain.graph.num_nodes, plain.graph.num_edges, graph.dim),
                        rel_tol=1e-12)


def test_reweighting_moves_degrees_toward_the_original(graph: Graph) -> None:
    """The point of the operation: restore the operator's fixed point.

    ``S`` fixes ``sqrt(deg)``, so deletion that changes every degree moves the
    fixed point and its error compounds with depth. Exact restoration is often
    infeasible -- an isolated node's degree cannot be recovered by any weighting
    -- so this asserts improvement plus honest diagnostics, not perfection.
    """
    from hgc.reduce import degree_preserving_weights

    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    red = compress(graph, budget_ratio=0.8, mix=0.0, cost_fn=model,
                   generator=torch.Generator().manual_seed(0))
    if red.graph.num_edges == 0:
        pytest.skip("nothing survived to reweight")

    target = degrees(graph) - 1.0
    before = degrees(red.graph) - 1.0
    w, report = degree_preserving_weights(red.graph, target)
    after = degrees(Graph(red.graph.edge_index, red.graph.x,
                          red.graph.num_nodes, w)) - 1.0

    reach = before > 0
    err_before = float((before[reach] - target[reach]).abs().sum())
    err_after = float((after[reach] - target[reach]).abs().sum())
    assert err_after < err_before, f"reweighting made degrees worse: {err_after} vs {err_before}"
    assert 0.0 <= report["feasible"] <= 1.0
    assert report["isolated"] >= 0.0


# ── the downstream task setup ───────────────────────────────────────────────


def test_whole_model_cost_is_affine_in_counts() -> None:
    """The budget solver recovers per-node and per-edge prices by unit
    differences, which is only valid if the whole-model price is affine."""
    m = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    kw = dict(d_in=128, hidden=256, n_classes=40, depth=3)
    price = cost.model_cost_fn(m, **kw)

    per_node = price(1, 0, 0) - price(0, 0, 0)
    per_edge = price(0, 1, 0) - price(0, 0, 0)
    for v, e in ((1000, 5000), (169343, 1157799), (7, 3)):
        assert math.isclose(price(v, e, 0),
                            price(0, 0, 0) + v * per_node + e * per_edge,
                            rel_tol=1e-9)


def test_whole_model_cost_charges_asymmetric_end_layers() -> None:
    """A depth-3 model is not three hidden layers.

    The first layer consumes the feature width and the last emits the class
    count, which on ogbn-arxiv is 40 against a hidden width of 256. Budgeting
    from a hidden layer alone misprices both ends.
    """
    m = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    v, e = 169343, 1157799
    total = cost.model_cost(m, v, e, d_in=128, hidden=256, n_classes=40, depth=3)
    hidden_only = 3 * m(v, e, 256, 256)
    assert total < hidden_only
    assert math.isclose(
        total,
        m(v, e, 128, 256) + m(v, e, 256, 256) + m(v, e, 256, 40),
        rel_tol=1e-12,
    )


def test_coarse_features_are_exact_on_a_trivial_partition(graph: Graph) -> None:
    """No merges means the model must see the original features untouched."""
    from gnn import coarse_features

    n = graph.num_nodes
    assignment = torch.arange(n)
    out = coarse_features(graph.x, assignment, degrees(graph), n)
    assert torch.allclose(out, graph.x, atol=1e-6)


def test_coarse_targets_never_read_a_non_training_label(graph: Graph) -> None:
    """Supervision comes from training members only, and supernodes without one
    are excluded from the loss.

    A supernode spanning train and test nodes is fine -- the partition never
    sees labels -- but its target must not be contaminated by the labels it is
    not entitled to.
    """
    from gnn import coarse_targets

    n, n_classes = graph.num_nodes, 5
    gen = torch.Generator().manual_seed(0)
    y = torch.randint(0, n_classes, (n,), generator=gen)
    train = torch.zeros(n, dtype=torch.bool)
    train[: n // 2] = True

    red = contract(graph, num_merges=n // 3)
    soft, supervised = coarse_targets(y, train, red.assignment,
                                      red.graph.num_nodes, n_classes)

    # flipping every label outside the training mask must change nothing
    y2 = y.clone()
    y2[~train] = (y2[~train] + 1) % n_classes
    soft2, supervised2 = coarse_targets(y2, train, red.assignment,
                                        red.graph.num_nodes, n_classes)
    assert torch.equal(supervised, supervised2)
    assert torch.allclose(soft, soft2)

    # every supervised row is a distribution; unsupervised rows are empty
    assert torch.allclose(soft[supervised].sum(1),
                          torch.ones(int(supervised.sum())), atol=1e-6)
    assert float(soft[~supervised].sum()) == 0.0


def test_models_run_at_every_depth_and_shape(graph: Graph) -> None:
    """Both architectures accept the shared operator and emit class logits."""
    from hgc import models as M

    for arch in ("gcn", "sage"):
        for depth in (2, 3, 4):
            net = M.build(arch, graph.dim, 16, 7, depth, dropout=0.0)
            out = net(M.operator(arch, graph), graph.x)
            assert out.shape == (graph.num_nodes, 7)
            assert bool(torch.isfinite(out).all())


def _weighted_path() -> tuple[Graph, torch.Tensor]:
    """Path 0-1-2, edge weights 2 and 1, self-loops 1, 3, 1, and its ``D^-1 (A+I)``.

    Non-unit loops are what a mass-quotient coarse graph carries. Weighted
    degrees are 3, 6 and 2, and the rows are worked by hand.
    """
    f64 = torch.float64
    g = Graph(edge_index=torch.tensor([[0, 1], [1, 2]]),
              x=torch.zeros(3, 1, dtype=f64), num_nodes=3,
              edge_weight=torch.tensor([2.0, 1.0], dtype=f64),
              self_loop=torch.tensor([1.0, 3.0, 1.0], dtype=f64))
    p = torch.tensor([[1 / 3, 2 / 3, 0.0],
                      [1 / 3, 1 / 2, 1 / 6],
                      [0.0, 1 / 2, 1 / 2]], dtype=f64)
    return g, p


def test_mean_aggregation_and_its_gradient_match_the_hand_built_operator() -> None:
    """``D^-1 (A+I) H`` forward, and its transpose applied to the gradient.

    The aggregator is asymmetric, so the backward is where an implementation
    that avoids materialising the transpose can go wrong while the forward
    still looks right.
    """
    from hgc import models as M

    g, p = _weighted_path()
    h = torch.tensor([[1.0, -2.0], [4.0, 0.5], [-3.0, 2.0]],
                     dtype=torch.float64, requires_grad=True)
    upstream = torch.tensor([[0.5, 1.0], [-1.0, 2.0], [3.0, -0.25]], dtype=torch.float64)

    out = M.mean_aggregate(M.operator("sage", g), h)
    out.backward(upstream)

    assert torch.allclose(out, p @ h.detach(), atol=1e-12)
    assert torch.allclose(h.grad, p.T @ upstream, atol=1e-12)


def test_sage_never_transposes_its_sparse_operator(graph: Graph, monkeypatch) -> None:
    """Forward and backward reuse the operator; no transposed copy is built.

    A transposed CSR copy is a second operator resident through the backward
    pass. On ogbn-arxiv it put GraphSAGE at 64 bytes of peak memory per edge
    against GCN's 24, and on the memory budget that moves the minimum reachable
    budget by measuring an implementation choice rather than the network.
    """
    from hgc import models as M

    real_t, real_transpose = torch.Tensor.t, torch.Tensor.transpose

    def refuse_sparse(real):
        def guarded(self, *args):
            if self.layout != torch.strided:
                raise AssertionError("a sparse operator was transposed")
            return real(self, *args)
        return guarded

    net = M.build("sage", graph.dim, 16, 7, 2, dropout=0.0)
    op = M.operator("sage", graph)
    monkeypatch.setattr(torch.Tensor, "t", refuse_sparse(real_t))
    monkeypatch.setattr(torch.Tensor, "transpose", refuse_sparse(real_transpose))
    net(op, graph.x).sum().backward()


def test_sage_is_invariant_to_scaling_every_weight(graph: Graph) -> None:
    """A mean does not change when every edge and loop weight is multiplied.

    Fails if the degree normalisation is dropped and the neighbour term
    becomes a weighted sum.
    """
    from hgc import models as M

    scaled = Graph(edge_index=graph.edge_index, x=graph.x, num_nodes=graph.num_nodes,
                   edge_weight=torch.full((graph.num_edges,), 7.0),
                   self_loop=torch.full((graph.num_nodes,), 7.0))
    torch.manual_seed(0)
    net = M.build("sage", graph.dim, 16, 7, 2, dropout=0.0).eval()
    assert torch.allclose(net(M.operator("sage", graph), graph.x),
                          net(M.operator("sage", scaled), graph.x), atol=1e-5)


# ── geometry measures ───────────────────────────────────────────────────────


def test_cka_sees_misalignment_that_effective_rank_cannot(graph: Graph) -> None:
    """The reason effective rank cannot be the geometry objective on its own.

    Permuting which node receives which representation leaves every singular
    value untouched, so effective rank is exactly unchanged while every node
    now holds the wrong vector. CKA collapses. If a compressor were optimised
    against rank alone, this is the failure it would be free to commit.
    """
    s = normalised_adjacency(graph)
    # in double precision, so this tests the algebra rather than the width of a
    # float32 Gram product on an ill-conditioned spectrum
    h = propagate(s, graph.x, 4)[-1].double()
    perm = torch.randperm(h.size(0), generator=torch.Generator().manual_seed(0))
    scrambled = h[perm]

    # exactly equal in exact arithmetic: (H[perm])^T H[perm] = H^T H
    assert math.isclose(metrics.effective_rank(h), metrics.effective_rank(scrambled),
                        rel_tol=1e-9)
    assert metrics.linear_cka(h, scrambled) < 0.1
    assert math.isclose(metrics.linear_cka(h, h), 1.0, rel_tol=1e-6)


def test_cka_is_invariant_to_scale_and_rotation(graph: Graph) -> None:
    """CKA measures arrangement, not units or basis -- which is what 'relative'
    means in the geometry objective."""
    s = normalised_adjacency(graph)
    h = propagate(s, graph.x, 3)[-1].double()
    g = torch.Generator().manual_seed(1)
    q, _ = torch.linalg.qr(torch.randn(h.size(1), h.size(1), generator=g, dtype=h.dtype))

    assert math.isclose(metrics.linear_cka(h, 7.5 * h), 1.0, rel_tol=1e-6)
    assert math.isclose(metrics.linear_cka(h, h @ q), 1.0, rel_tol=1e-6)


# ── the two coarse operators ────────────────────────────────────────────────


def _operators(graph: Graph, merges: int, quotient: str):
    """Dense ``S``, ``S_c``, ``P`` and ``Q`` for one coarsening."""
    red = contract(graph, num_merges=merges, quotient=quotient)
    n, n_c = graph.num_nodes, red.graph.num_nodes
    deg = degrees(graph).double()
    mass = torch.zeros(n_c, dtype=torch.float64).index_add_(0, red.assignment, deg)

    p = torch.zeros(n, n_c, dtype=torch.float64)
    p[torch.arange(n), red.assignment] = (deg / mass[red.assignment]).sqrt()
    s = normalised_adjacency(graph).to_dense().double()
    s_c = normalised_adjacency(red.graph).to_dense().double()
    return red, s, s_c, p, p @ p.T, deg, mass


def test_mass_quotient_is_exactly_the_galerkin_projection(graph: Graph) -> None:
    """``S_c = P^T S P``, hence ``P S_c P^T = Q S Q`` exactly.

    Retaining the cluster's internal edge mass as a weighted self-loop makes the
    coarse operator the exact Galerkin projection of the original. That is what
    licenses a two-level error analysis: the compressed propagation at depth k
    is exactly ``(Q S Q)^k X``, with no operator defect to account for.
    """
    red, s, s_c, p, q, _, mass = _operators(graph, graph.num_nodes // 3, "mass")
    assert torch.allclose(s_c, p.T @ s @ p, atol=1e-9)
    assert torch.allclose(p @ s_c @ p.T, q @ s @ q, atol=1e-9)
    # its own degree equals the original cluster degree mass
    assert torch.allclose(degrees(red.graph).double(), mass, rtol=1e-9)


def test_unit_quotient_is_not_the_galerkin_projection(graph: Graph) -> None:
    """The original operation has a real, measurable operator defect.

    Not a rounding issue. Discarding intra-cluster mass and inserting a unit
    self-loop leaves the coarse operator far from the projection, on an operator
    whose norm is 1. Both quotients are kept precisely so this is reported
    rather than assumed away.
    """
    red, s, s_c, p, q, deg, mass = _operators(graph, graph.num_nodes // 3, "unit")
    if red.graph.num_nodes == graph.num_nodes:
        pytest.skip("nothing merged")
    defect = float(torch.linalg.matrix_norm(s_c - p.T @ s @ p, 2))
    assert defect > 1e-3, "expected a genuine defect; if this vanishes, re-derive"

    # and its own degree undershoots the cluster mass by |c| - 1 + W_cc
    assert bool((degrees(red.graph).double() <= mass + 1e-9).all())
    assert float((mass - degrees(red.graph).double()).max()) > 0


def test_both_quotients_preserve_the_projector_fixed_point(graph: Graph) -> None:
    """``Q sqrt(d) = sqrt(d)`` holds for either quotient.

    Worth separating from the operator question. ``Q`` is built from ``P``
    alone, so it never depended on which quotient produced the coarse graph;
    only ``P sqrt(d_coarse) = sqrt(d)`` does, and that needs the mass quotient.
    """
    for quotient in ("unit", "mass"):
        red, _, _, p, q, deg, mass = _operators(graph, graph.num_nodes // 3, quotient)
        v = deg.sqrt()
        assert torch.allclose(q @ v, v, atol=1e-9)
        assert torch.allclose(p @ mass.sqrt(), v, atol=1e-9)

        own = degrees(red.graph).double().sqrt()
        lifted_own = p @ own
        if quotient == "mass":
            assert torch.allclose(lifted_own, v, atol=1e-9)
        elif red.graph.num_nodes < graph.num_nodes:
            assert not torch.allclose(lifted_own, v, atol=1e-3)


def test_mass_quotient_conserves_total_degree(graph: Graph) -> None:
    """Coarse row sums equal the original cluster degree masses, exactly."""
    red = contract(graph, num_merges=graph.num_nodes // 3, quotient="mass")
    deg = degrees(graph).double()
    mass = torch.zeros(red.graph.num_nodes, dtype=torch.float64).index_add_(
        0, red.assignment, deg)
    assert math.isclose(float(degrees(red.graph).sum()), float(deg.sum()), rel_tol=1e-9)
    assert torch.allclose(degrees(red.graph).double(), mass, rtol=1e-9)


# ── the cost-aware matching score ───────────────────────────────────────────


def test_merge_damage_is_the_exact_projection_residual(graph: Graph) -> None:
    """The damage term equals the error merging that pair actually causes.

    Not a proxy. Under the degree-consistent pair, merging ``u`` and ``v``
    replaces their two signals with the projection onto the in-cluster
    ``sqrt(deg)`` direction, so the residual is available in closed form. This
    test merges exactly one pair and checks the formula against the measured
    ``||X - P R X||_F^2``. If it ever fails, the matching is scoring something
    other than the error it is judged by.
    """
    from hgc.reduce import _merge_score

    deg = degrees(graph).double()
    x = graph.x.double()
    u, v = (int(i) for i in graph.edge_index[:, 0])

    # partition with exactly one merged pair
    assignment = torch.arange(graph.num_nodes)
    assignment[v] = u
    _, assignment = torch.unique(assignment, return_inverse=True)
    n_c = int(assignment.max()) + 1

    scale = degree_scale(assignment, deg, n_c)
    round_trip = lift_degree(
        restrict_degree(x, assignment, scale, n_c), assignment, scale)
    measured = float(((x - round_trip) ** 2).sum())

    du, dv = float(deg[u]), float(deg[v])
    predicted = (du * dv / (du + dv)) * float(
        ((x[u] / du**0.5 - x[v] / dv**0.5) ** 2).sum())
    assert math.isclose(measured, predicted, rel_tol=1e-6, abs_tol=1e-9)


def test_common_neighbours_matches_brute_force(graph: Graph) -> None:
    """The shared overlap count, against the definition."""
    from hgc.reduce import _common_neighbours

    common, smallest = _common_neighbours(graph)
    nbr = [set() for _ in range(graph.num_nodes)]
    for a, b in graph.edge_index.t().tolist():
        nbr[a].add(b)
        nbr[b].add(a)
    for e, (a, b) in enumerate(graph.edge_index.t().tolist()):
        assert int(common[e]) == len(nbr[a] & nbr[b])
        assert int(smallest[e]) == min(len(nbr[a]), len(nbr[b]))


# ── edge deletion scoring ───────────────────────────────────────────────────


def test_sparsify_reports_inclusion_probabilities(graph: Graph) -> None:
    """Survivors carry the probability that kept them, for Horvitz-Thompson use.

    Without this the effective-resistance arm cannot apply its own reweighting,
    and a baseline stripped of its reweighting is a straw man rather than a
    comparison.
    """
    from hgc.reduce import sparsify

    res = sparsify(graph, graph.num_edges // 3,
                   generator=torch.Generator().manual_seed(0),
                   deletion="redundancy")
    assert res.graph.num_edges == graph.num_edges - graph.num_edges // 3
    assert res.num_deleted == graph.num_edges // 3
    assert res.keep_prob is not None
    assert res.keep_prob.numel() == res.graph.num_edges
    assert bool(((res.keep_prob > 0) & (res.keep_prob <= 1)).all())


def test_deletion_registry_lists_every_strategy(graph: Graph) -> None:
    """Every registered name returns one finite score per edge, and a dict.

    The diagnostics half of the contract is checked here rather than only for
    the strategy that currently has something to say, because a caller
    journals whatever it is handed without knowing which strategy produced it.
    A scorer returning a bare tensor would fail far from here, mid-sweep.
    """
    from hgc.reduce import DELETION_SCORES

    for name, fn in DELETION_SCORES.items():
        score, diagnostics = fn(graph, None)
        assert score.numel() == graph.num_edges, name
        assert bool(torch.isfinite(score).all()), name
        assert bool((score >= 0).all()), name
        assert isinstance(diagnostics, dict), name
        assert all(isinstance(v, float) for v in diagnostics.values()), name


def test_random_deletion_reproduces_a_seeded_randperm(graph: Graph) -> None:
    """The matched-cost control must be bit-for-bit reproducible from its seed.

    ``random`` is this study's matched-cost control for deletion, and the
    thesis reports that redundancy-weighted sampling beats it at every budget.
    The reproducibility appendix promises exact commands and seeds, so a
    seeded ``random`` run must reproduce the exact edge set every time -- not
    merely a differently-drawn uniform permutation. Routing ``random`` through
    the Gumbel top-k machinery used for scored strategies would silently
    change what a fixed seed selects, which is precisely the "is a control
    really controlled" failure this codebase already had to learn from once.
    """
    from hgc.reduce import sparsify

    n_del = graph.num_edges // 3
    seed = 0
    res = sparsify(graph, n_del, generator=torch.Generator().manual_seed(seed),
                   deletion="random")

    order = torch.randperm(graph.num_edges, generator=torch.Generator().manual_seed(seed))
    kill = torch.zeros(graph.num_edges, dtype=torch.bool)
    kill[order[:n_del]] = True
    expected = graph.edge_index[:, ~kill]

    assert torch.equal(res.graph.edge_index, expected)
    assert res.keep_prob is not None
    q = res.graph.num_edges
    assert torch.allclose(
        res.keep_prob, torch.full((q,), q / graph.num_edges, dtype=torch.float64)
    )


@pytest.mark.parametrize("strategy", ["feature", "random", "cost"])
def test_matching_order_is_a_permutation(graph: Graph, strategy: str) -> None:
    """Every strategy must offer each edge exactly once, in some order."""
    from hgc.reduce import matching_order

    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    order = matching_order(graph, generator=torch.Generator().manual_seed(0),
                           strategy=strategy, cost_fn=model)
    assert sorted(order.tolist()) == list(range(graph.num_edges))


def test_cost_matching_prefers_high_saving_at_equal_damage() -> None:
    """Between two equally damaging merges, the cheaper budget wins.

    The whole point of the change. The feature-only score cannot express this,
    which is why it needed 45% more merges than a random control to reach the
    same budget on ogbn-arxiv.
    """
    from hgc.reduce import _merge_score

    # a triangle plus a pendant: edge 0-1 sits in the triangle and shares a
    # neighbour, edge 0-3 shares none, and features are set so damage matches
    edge_index = torch.tensor([[0, 0, 1, 0], [1, 2, 2, 3]])
    x = torch.zeros(4, 2)
    x[1] = x[3] = torch.tensor([1.0, 0.0])
    g = Graph(edge_index, x, 4)
    g.validate()

    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    score = _merge_score(g, model)
    assert score[0] > score[3], (
        "merging into the triangle collapses a parallel superedge and must "
        f"outscore the pendant: {score.tolist()}"
    )


# ── the budget round-trip: the strongest invariant ──────────────────────────


def test_full_budget_round_trips_to_zero_error(graph: Graph) -> None:
    """At budget 1.0 nothing is removed and the error is EXACTLY zero.

    This composes the whole pipeline -- propagate, contract, coarsen the
    adjacency, restrict, propagate again, lift -- and asserts it is the
    identity. A non-zero result localises a bug to whichever stage broke it.
    """
    red = compress(graph, budget_ratio=1.0, mix=0.5, cost_fn=cost.M1_PROPOSAL)
    assert red.num_contractions == 0
    assert red.num_deletions == 0
    assert red.graph.num_nodes == graph.num_nodes
    assert red.graph.num_edges == graph.num_edges

    k = 6
    ref = propagate(normalised_adjacency(graph), graph.x, k)
    coarse = propagate(normalised_adjacency(red.graph), red.graph.x, k)
    lifted = [lift(h, red.assignment) for h in coarse]

    errs = metrics.propagation_error_by_depth(ref, lifted)
    assert max(errs) < 1e-12, f"identity compression is lossy: {errs}"


@pytest.mark.parametrize("mix", [0.0, 0.5, 1.0])
def test_compression_respects_node_and_edge_counts(graph: Graph, mix: float) -> None:
    red = compress(graph, budget_ratio=0.6, mix=mix,
                   cost_fn=cost.M1_PROPOSAL,
                   generator=torch.Generator().manual_seed(1))
    assert red.graph.num_nodes <= graph.num_nodes
    assert red.graph.num_edges <= graph.num_edges
    assert int(red.assignment.max()) == red.graph.num_nodes - 1
    if mix == 0.0:
        assert red.num_contractions == 0
        assert red.graph.num_nodes == graph.num_nodes


@pytest.mark.parametrize("mix", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("ratio", [0.9, 0.75, 0.6])
def test_budget_binds_at_every_mix(graph: Graph, mix: float, ratio: float) -> None:
    """Achieved cost lands on the target for EVERY mix, not just pure deletion.

    The invariant the whole comparison rests on. Contraction removes
    intra-cluster edges and collapses parallel superedges on top of the node it
    was charged for, so an open-loop merge schedule overshoots the saving badly
    -- on ogbn-arxiv, a nominal 0.70 budget landed at 0.35 and handed the
    coarsening arm twice the compute of the deletion arm. If this test fails,
    every family comparison in the thesis is uncontrolled.
    """
    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    c0 = model(graph.num_nodes, graph.num_edges, graph.dim)

    red = compress(graph, budget_ratio=ratio, mix=mix, cost_fn=model,
                   generator=torch.Generator().manual_seed(2))
    achieved = model(red.graph.num_nodes, red.graph.num_edges, graph.dim) / c0

    if not red.reached:
        pytest.skip(f"budget {ratio} is below this graph's floor")
    # One merge or one edge is the granularity; the tolerance is that, not a
    # fudge factor. Both are far below any effect the experiment reports.
    granularity = (c0 - model(graph.num_nodes - 1, graph.num_edges, graph.dim)) / c0
    assert abs(achieved - ratio) <= max(2 * granularity, 0.02), (
        f"mix={mix} ratio={ratio}: achieved {achieved:.3f}, "
        f"{red.num_contractions} merges and {red.num_deletions} deletions"
    )


def test_mix_moves_the_saving_between_families(graph: Graph) -> None:
    """At fixed budget, raising mix must shift work from deletion to contraction.

    Guards the redefinition of ``mix`` as a share of COST, not of nodes: the
    two families must trade off monotonically at a constant achieved cost.
    """
    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    runs = [compress(graph, budget_ratio=0.7, mix=m, cost_fn=model,
                     generator=torch.Generator().manual_seed(5))
            for m in (0.0, 0.5, 1.0)]

    merges = [r.num_contractions for r in runs]
    assert merges[0] == 0 < merges[1] <= merges[2]
    assert runs[0].num_deletions > runs[2].num_deletions


def test_unreachable_budget_is_flagged_not_silently_missed() -> None:
    """Below the sparsification floor, pure deletion must say so.

    A run that quietly reports a budget it never reached is worse than a run
    that fails: it enters the comparison as if it were matched.
    """
    model = cost.CostModel({"E_dout": 1.0, "V_din_dout": 1.0})
    g = stochastic_block(n=200, d=32, seed=0)
    floor = cost.sparsification_floor(model, g.num_nodes, g.num_edges, g.dim)
    assert floor > 0.1, "pick a tighter budget; this graph has no floor to test"

    red = compress(g, budget_ratio=floor / 2, mix=0.0, cost_fn=model,
                   generator=torch.Generator().manual_seed(0))
    assert not red.reached
    assert red.graph.num_edges == 0        # it deleted everything and still missed

    ok = compress(g, budget_ratio=min(0.99, (1 + floor) / 2), mix=0.0,
                  cost_fn=model, generator=torch.Generator().manual_seed(0))
    assert ok.reached


def test_the_default_size_cap_is_four_and_does_not_depend_on_the_graph() -> None:
    """The cap default is 4, in one named place, for every graph.

    The untuned rule ``max(2, |V| // 12)`` costs up to 10.07 accuracy points on
    Reddit and 1.86 on ogbn-arxiv. Both halves of this test matter. That the
    value is 4 is the measured result. That it takes no argument keeps the cap
    one number: a rule that scales with ``|V|`` makes the effective cap a
    different number per dataset and leaves ``None`` in a journal meaning
    different things in different files.

    A cap of 1 would admit no merge at all and turn every contraction arm
    silently into pure deletion, so the value must stay at 2 or above whatever
    else changes -- that is asserted rather than assumed, because it is the
    failure mode that would look like a null result rather than an error.
    """
    import inspect

    from hgc.reduce import default_size_cap

    assert default_size_cap() == 4
    assert default_size_cap() >= 2
    assert not inspect.signature(default_size_cap).parameters, (
        "the default no longer depends on the graph; a parameter invites a "
        "per-dataset rule to reappear without a per-dataset measurement")


def test_the_schedule_reports_the_cap_it_actually_ran() -> None:
    """``size_cap`` on the instance is the resolved cap, never the flag.

    Every sweep journals it as ``size_cap_effective`` by reading this
    attribute, and that field exists because the flag alone records ``None``
    whenever the default was taken -- which leaves a row interpretable only by
    knowing which default was in the tree on the day it was written. Checked on
    both schedules a sweep can build, because one ``--size-cap`` flag resolves
    to two different caps within a single sweep: the Loukas arm is uncapped at
    its own default, deliberately, so that the reproduction stays Loukas.
    """
    from hgc.baselines import LoukasSchedule
    from hgc.reduce import default_size_cap

    g = stochastic_block(n=60, d=8, seed=0)
    gen = torch.Generator().manual_seed(0)

    assert contraction_schedule(g, generator=gen).size_cap == default_size_cap()
    assert contraction_schedule(g, generator=gen, size_cap=4).size_cap == 4
    assert LoukasSchedule(g, k=4).size_cap == g.num_nodes
    assert LoukasSchedule(g, k=4, size_cap=4).size_cap == 4


def test_schedule_base_declares_the_interface_compress_uses() -> None:
    """The four members ``compress`` touches are the whole contract.

    Named explicitly so a second schedule implementation can be checked against
    it rather than against ``ContractionSchedule``'s internals. Checked on a
    real instance, not the class object: ``graph``, ``quotient`` and
    ``size_cap`` are instance state set in ``__init__``, so a class-level
    ``hasattr`` would only prove a placeholder existed, not that the
    interface works. Not parametrised over the ``graph`` fixture -- one
    concrete instance is enough to exercise the interface itself, and this
    test is about the shape of the contract, not about any particular graph.
    """
    from hgc.reduce import _ReplaySchedule

    g = stochastic_block(n=40, d=8, seed=0)
    schedule = contraction_schedule(g, generator=torch.Generator().manual_seed(0))
    assert isinstance(schedule, _ReplaySchedule)

    assert schedule.graph is g
    assert isinstance(schedule.exhausted, bool)
    for name in ("counts", "reduction", "assignment"):
        assert callable(getattr(schedule, name)), name

    # A subclass that forgets to supply its own event source must fail
    # loudly, not silently inherit a no-op and report a coarsening that
    # never coarsens.
    with pytest.raises(NotImplementedError):
        _ReplaySchedule._advance(schedule, 1)


def test_contraction_schedule_is_nested_and_monotone(graph: Graph) -> None:
    from schedule_contract import assert_schedule_is_nested

    assert_schedule_is_nested(
        contraction_schedule(graph, generator=torch.Generator().manual_seed(0)),
        graph.num_nodes)


def test_schedule_reuse_matches_a_fresh_schedule(graph: Graph) -> None:
    """Reusing one schedule across budgets must change nothing.

    The experiment shares a schedule across the whole budget ladder for speed.
    That is only sound if it is unobservable.
    """
    model = cost.CostModel({"E_dout": 3e-9, "V_din_dout": 1e-9, "V_dout": 8e-8})
    shared = contraction_schedule(graph, generator=torch.Generator().manual_seed(11))

    for ratio in (0.9, 0.7, 0.5):
        a = compress(graph, budget_ratio=ratio, mix=0.5, cost_fn=model,
                     generator=torch.Generator().manual_seed(3), schedule=shared)
        b = compress(graph, budget_ratio=ratio, mix=0.5, cost_fn=model,
                     generator=torch.Generator().manual_seed(3),
                     schedule=contraction_schedule(
                         graph, generator=torch.Generator().manual_seed(11)))
        assert (a.num_contractions, a.graph.num_nodes, a.graph.num_edges) == (
            b.num_contractions, b.graph.num_nodes, b.graph.num_edges)


def test_compression_is_deterministic_given_a_seed(graph: Graph) -> None:
    def run() -> tuple[int, int]:
        r = compress(graph, budget_ratio=0.6, mix=0.5, cost_fn=cost.M1_PROPOSAL,
                     generator=torch.Generator().manual_seed(7))
        return r.graph.num_nodes, r.graph.num_edges

    assert run() == run()


# ── the edgeless arm ────────────────────────────────────────────────────────
#
# The lower asymptote of the fidelity branch: the accuracy left when every edge
# is gone. The budget solver cannot reach it -- the minimum reachable budgets
# are 0.5034 on Reddit's memory budget and 0.0666 on its runtime budget, both
# above the edge-free point -- so it is constructed rather than solved for.
# Fitted freely that asymptote runs to -47 and -6800, which is why the
# saturating branch cannot be compared against the logarithm without measuring
# it.


def test_edgeless_removes_every_edge_and_merges_nothing(graph: Graph) -> None:
    red = edgeless(graph)
    assert red.graph.num_edges == 0
    assert red.graph.num_nodes == graph.num_nodes
    assert red.num_contractions == 0
    assert red.num_deletions == graph.num_edges
    assert red.n_original == graph.num_nodes
    assert red.m_original == graph.num_edges
    assert torch.equal(red.assignment, torch.arange(graph.num_nodes))
    red.graph.validate()


def test_edgeless_operator_is_the_identity(graph: Graph) -> None:
    """`S = D^-1/2 (A + I) D^-1/2` with no edges is exactly `I`.

    The whole point of the arm: with `A = 0` the model is an MLP on the node
    features, which is what "the accuracy with every edge removed" has to mean.
    Degrees include the self-loop, so the degree here is one and nothing
    divides by zero -- but a graph with no edges is the one input on which that
    convention is load-bearing rather than cosmetic, and an operator of NaNs
    would train to a plausible-looking number rather than failing.
    """
    s = normalised_adjacency(edgeless(graph).graph).to_dense()
    assert torch.isfinite(s).all()
    assert torch.allclose(s, torch.eye(graph.num_nodes, dtype=s.dtype), atol=TOL)


def test_edgeless_lands_on_the_sparsification_floor(graph: Graph) -> None:
    """Its achieved cost IS the floor, at any price with a node term.

    The floor is defined as `price(n, 0, d) / price(n, m, d)`, so the arm that
    deletes every edge is the floor's own construction. Recording it this way
    keeps the edgeless row commensurable with every budgeted row in the study
    rather than being a number from somewhere else.
    """
    price = cost.model_cost_fn(cost.M1_PROPOSAL, d_in=graph.dim, hidden=16,
                               n_classes=4, depth=2)
    red = edgeless(graph)
    c0 = price(graph.num_nodes, graph.num_edges, graph.dim)
    achieved = price(red.graph.num_nodes, red.graph.num_edges, graph.dim) / c0
    assert achieved == pytest.approx(price(graph.num_nodes, 0, graph.dim) / c0)
    assert red.reached


# ── the cost model ──────────────────────────────────────────────────────────


def test_cost_matches_the_stated_formula() -> None:
    """Each undirected edge is charged in both directions."""
    m = cost.CostModel({"E_dout": 1.7, "V_din_dout": 1.0})
    n_nodes, n_edges, d = 90, 258, 8
    expected = 1.7 * 2 * n_edges * d + 1.0 * n_nodes * d * d
    assert math.isclose(m(n_nodes, n_edges, d), expected, rel_tol=1e-12)


def test_sparsification_floor_is_the_node_term_share() -> None:
    """Deleting every edge still leaves the node term.

    On a low-degree graph at realistic width the floor is high, which means
    pure deletion is INELIGIBLE for tight budgets rather than merely worse.
    """
    m = cost.CostModel({"E_dout": 1.0, "V_din_dout": 1.0})
    floor = cost.sparsification_floor(m, n_nodes=2708, n_edges=5278, d=64)
    node_term = 2708 * 64 * 64
    edge_term = 2 * 5278 * 64
    assert math.isclose(floor, node_term / (node_term + edge_term), rel_tol=1e-12)
    assert floor > 0.9  # citation graph at width 64: deletion can barely move


def test_fit_recovers_known_coefficients() -> None:
    """Synthetic timings from known coefficients must be recovered exactly."""
    truth = {"E_dout": 3e-9, "V_din_dout": 1e-9}
    model = cost.CostModel(truth)

    rows = [(v, e, d) for v in (1000, 5000, 20000)
            for e in (4000, 40000, 200000) for d in (16, 64, 256)]
    times = [model(v, e, d) for v, e, d in rows]

    res = cost.fit(times, [r[0] for r in rows], [r[1] for r in rows],
                   [r[2] for r in rows], [r[2] for r in rows],
                   terms=("E_dout", "V_din_dout"))
    assert res.median_ape < 1e-9
    for k, v in truth.items():
        assert math.isclose(res.model.coef[k], v, rel_tol=1e-6)


# ── the degenerate case the thesis is built around ──────────────────────────


def test_disconnection_can_inflate_rank() -> None:
    """Aggressive deletion raises effective rank while wrecking the graph.

    The reason the geometry objective must be RELATIVE. If this ever stops
    holding, re-examine the claim in the thesis rather than the test.
    """
    g = barbell(n=160, d=8, seed=1)
    ref = propagate(normalised_adjacency(g), g.x, 6)[-1]
    er_ref = metrics.effective_rank(ref)

    red = compress(g, budget_ratio=0.05, mix=0.0, cost_fn=cost.M1_PROPOSAL,
                   generator=torch.Generator().manual_seed(0))
    got = propagate(normalised_adjacency(red.graph), red.graph.x, 6)[-1]

    conn = metrics.connectivity(red.graph.edge_index, red.graph.num_nodes)
    assert conn["components"] > 1
    assert metrics.effective_rank(got) > er_ref


def _components_by_union_find(edge_index: torch.Tensor, num_nodes: int) -> dict:
    """The obvious Python implementation, kept only as a test oracle."""
    parent = list(range(num_nodes))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if edge_index.numel():
        for u, v in edge_index.t().tolist():
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[rv] = ru

    sizes: dict[int, int] = {}
    for i in range(num_nodes):
        r = find(i)
        sizes[r] = sizes.get(r, 0) + 1
    largest = max(sizes.values()) if sizes else 0
    return {
        "components": len(sizes),
        "isolated": sum(1 for s in sizes.values() if s == 1),
        "largest": largest,
        "largest_fraction": largest / num_nodes if num_nodes else 0.0,
    }


def test_vectorised_connectivity_matches_union_find(graph: Graph) -> None:
    """Label propagation must agree with a plain union-find, exactly.

    The vectorised version exists because the Python one does not survive a
    57-million-edge graph. Speed is worthless if it changes an answer, so it is
    pinned against the implementation it replaced.
    """
    assert metrics.connectivity(graph.edge_index, graph.num_nodes) == \
        _components_by_union_find(graph.edge_index, graph.num_nodes)


def test_vectorised_connectivity_on_fragmented_graphs() -> None:
    """The cases that matter: heavy fragmentation and total isolation.

    Component counts are read next to every rank number in the sweep, and the
    degenerate configurations are exactly the ones with thousands of tiny
    components -- so those, not the connected case, are what must be right.
    """
    g = stochastic_block(n=200, d=8, seed=2)
    gen = torch.Generator().manual_seed(0)
    for keep in (0.5, 0.1, 0.02, 0.0):
        m = g.num_edges
        mask = torch.rand(m, generator=gen) < keep
        ei = g.edge_index[:, mask]
        assert metrics.connectivity(ei, g.num_nodes) == \
            _components_by_union_find(ei, g.num_nodes)


def test_connectivity_counts_are_consistent() -> None:
    g = stochastic_block(n=60, d=4, seed=0)
    conn = metrics.connectivity(g.edge_index, g.num_nodes)
    assert 1 <= conn["components"] <= g.num_nodes
    assert conn["largest"] <= g.num_nodes
    assert 0.0 < conn["largest_fraction"] <= 1.0

    empty = metrics.connectivity(torch.zeros(2, 0, dtype=torch.int64), 5)
    assert empty["components"] == 5 and empty["isolated"] == 5


# ── the memory model and its floor ──────────────────────────────────────────


def test_memory_is_affine_in_counts() -> None:
    """``compress`` recovers per-node and per-edge prices by unit differences.

    That recovery is exact only if the price is affine in ``(n_nodes,
    n_edges)``. It is what lets the existing closed-loop budget solver bisect
    against memory without any change to ``reduce``.
    """
    m = memory.MemoryModel(per_node=0.0060, per_edge=2.4e-5, const=100.0)
    price = memory.model_memory_fn(m)
    base = price(0, 0, 128)
    per_node = price(1, 0, 128) - base
    per_edge = price(0, 1, 128) - base
    for n, e in ((10, 7), (1000, 5000), (169343, 1157799)):
        assert math.isclose(price(n, e, 128), base + n * per_node + e * per_edge,
                            rel_tol=1e-9)


def test_memory_floor_is_the_node_term_share() -> None:
    """Deleting every edge leaves every node-proportional term standing."""
    m = memory.MemoryModel(per_node=0.0060, per_edge=2.4e-5, const=100.0)
    n, e = 169343, 1157799
    floor = memory.memory_floor(m, n, e)
    assert math.isclose(floor, m(n, 0) / m(n, e), rel_tol=1e-12)


def test_memory_floor_inverts_against_the_runtime_floor() -> None:
    """The measured result this module exists to express.

    On a low-degree graph the runtime floor is moderate -- deletion buys real
    savings -- while the memory floor is near 1, because peak full-batch memory
    is dominated by node-count terms. On a dense graph the ordering reverses.
    Coefficients are the fitted ogbn-arxiv GCN depth-2 values; the assertion is
    on the qualitative inversion, which is the claim.
    """
    m = memory.MemoryModel(per_node=0.006029, per_edge=2.401e-5, const=0.0)
    sparse = memory.memory_floor(m, 169343, 1157799)   # avg degree 13.7
    dense = memory.memory_floor(m, 232965, 57307946)   # avg degree 492
    assert sparse > 0.95, "deletion should barely move memory on a sparse graph"
    assert dense < 0.60, "deletion should move memory on a dense graph"
    assert sparse > dense


def test_memory_floor_crosses_one_half_near_degree_490() -> None:
    """The boundary is smooth in average degree, not a sparse/dense divide.

    Predicted from ogbn-arxiv coefficients alone; Reddit's average degree is
    492 and its MEASURED floor is 0.5034.
    """
    m = memory.MemoryModel(per_node=0.006029, per_edge=2.401e-5, const=0.0)
    assert memory.floor_at_degree(m, 169343, 5) > 0.98
    assert 0.48 < memory.floor_at_degree(m, 169343, 490) < 0.52
    assert memory.floor_at_degree(m, 169343, 5) > memory.floor_at_degree(m, 169343, 490)


def test_memory_fit_recovers_known_coefficients() -> None:
    """Synthetic readings from known coefficients must be recovered."""
    truth = memory.MemoryModel(per_node=0.0060, per_edge=2.4e-5, const=100.0)
    rows = [(n, e) for n in (120000, 169343, 230000)
            for e in (0, 500000, 40000000)]
    obs = [truth(n, e) for n, e in rows]
    got = memory.fit(obs, rows)
    assert got.median_ape < 1e-9
    for field in ("per_node", "per_edge", "const"):
        assert math.isclose(getattr(got.model, field), getattr(truth, field),
                            rel_tol=1e-6)


# ── the measured training-step model ────────────────────────────────────────


def test_step_time_is_affine_in_counts() -> None:
    """``compress`` recovers per-node and per-edge prices by unit differences.

    Same contract as the memory price above. It is what lets the closed-loop
    solver bisect against measured runtime with no change to ``reduce``.
    """
    m = cost.StepTimeModel(per_node=1.21e-4, per_edge=2.06e-5, const=7.72)
    price = cost.step_time_fn(m)
    base = price(0, 0, 128)
    per_node = price(1, 0, 128) - base
    per_edge = price(0, 1, 128) - base
    for n, e in ((10, 7), (1000, 5000), (169343, 1157799)):
        assert math.isclose(price(n, e, 128), base + n * per_node + e * per_edge,
                            rel_tol=1e-9)


def test_step_fit_recovers_known_coefficients() -> None:
    """Synthetic readings from known coefficients must be recovered."""
    truth = cost.StepTimeModel(per_node=1.21e-4, per_edge=2.06e-5, const=7.72)
    rows = [(n, e) for n in (130000, 169343, 230000)
            for e in (0, 500000, 1157799)]
    got = cost.fit_step([truth(n, e) for n, e in rows], rows)
    assert got.median_ape < 1e-9
    for field in ("per_node", "per_edge", "const"):
        assert math.isclose(getattr(got.model, field), getattr(truth, field),
                            rel_tol=1e-6)


def test_step_fit_never_returns_a_negative_price() -> None:
    """The constraint that stops a collinear design producing nonsense.

    A compression ladder shrinks node and edge counts TOGETHER, so on a graph
    where one term dominates the two are nearly collinear and an unconstrained
    fit is free to pay for a huge edge coefficient with a negative node one. It
    predicts well and means nothing: measured on the Reddit ladder, an
    unconstrained fit returns a negative per-node coefficient at 0.72% median
    error. More nodes cannot cost less time, and the fit must not be able to
    say so.
    """
    # a ladder that only ever moves the two counts together
    rows = [(n, 250 * n) for n in (100000, 140000, 180000, 220000)]
    edge_only = cost.StepTimeModel(per_node=0.0, per_edge=1e-5, const=5.0)
    got = cost.fit_step([edge_only(n, e) for n, e in rows], rows)
    assert got.model.per_node >= 0.0
    assert got.model.per_edge >= 0.0
    assert got.model.const >= 0.0


def test_step_floor_is_the_graph_independent_share() -> None:
    """Deleting every edge leaves the node terms AND the constant standing.

    The constant is the whole point. The forward-layer model carries ``t0 = 0``
    and therefore places this floor too low; a training step keeps its
    optimiser update and parameter gradients however few edges survive.
    """
    m = cost.StepTimeModel(per_node=1.21e-4, per_edge=2.06e-5, const=7.72)
    n, e = 169343, 1157799
    assert math.isclose(cost.step_floor(m, n, e), m(n, 0) / m(n, e), rel_tol=1e-12)

    without_const = cost.StepTimeModel(m.per_node, m.per_edge, 0.0)
    assert cost.step_floor(m, n, e) > cost.step_floor(without_const, n, e), \
        "pricing the constant must raise the floor, never lower it"


def test_a_node_price_error_shifts_compute_between_the_arms() -> None:
    """How a wrong per-node/per-edge price moves compute between the arms.

    The step coefficients below were fitted while the sparse backward pass
    still materialised the transposed operator, and set per-node/per-edge at
    5.89 against the forward-layer price's 9.23. Because contraction removes
    nodes and deletion removes edges, that gap is not symmetric noise: at a
    budget both arms are priced to meet, the arm whose removals the price
    overvalues ends up with more real compute -- here contraction. With the
    symmetric backward the measured ratio is 19.7, so the layer price
    undervalues node removal and contraction runs under its target instead
    (``hgc.cost``). This reproduces the mechanism from two coefficient sets
    alone.
    """
    measured = cost.StepTimeModel(per_node=1.2128e-4, per_edge=2.059e-5,
                                  const=7.72)
    n0, m0 = 169343, 1157799
    target = 0.8
    t0 = measured(n0, m0)

    # Pure deletion, priced by the LAYER model: node price 9.23x the edge
    # price, no constant. Solve for the edge count each arm is told to hit.
    layer_node, layer_edge = 9.23, 1.0
    layer_total = layer_node * n0 + layer_edge * m0
    edges_left = (target * layer_total - layer_node * n0) / layer_edge
    deletion_measured = measured(n0, edges_left) / t0

    # Pure contraction at the same layer-priced budget, holding average degree
    # so the comparison isolates the node/edge split rather than the schedule.
    nodes_left = target * layer_total / (layer_node + layer_edge * m0 / n0)
    contraction_measured = measured(nodes_left, nodes_left * m0 / n0) / t0

    assert deletion_measured < target < contraction_measured, (
        "the layer price should leave deletion under budget and contraction "
        "over it in measured time")
    assert contraction_measured - deletion_measured > 0.02, (
        "and the gap should be large enough to matter")


# ── the sweep's journal key ─────────────────────────────────────────────────


def test_run_key_is_stable_for_existing_journal_rows() -> None:
    """Adding arms must not invalidate 805 already-recorded runs.

    The journal resumes by key. If the key changes, a resumed sweep silently
    re-runs everything and an appended journal ends up holding two encodings of
    the same configuration.
    """
    from gnn import run_key

    old = dict(dataset="reddit", arch="gcn", depth=2, matching="ward",
               budget_ratio=0.52, mix=0.5, seed=3)
    assert run_key(old) == "reddit|gcn|2|ward|0.52|0.5|3"

    explicit_default = dict(old, deletion="redundancy", reweight="none")
    assert run_key(explicit_default) == run_key(old)

    baseline = dict(old, deletion="resistance", reweight="inverse_prob")
    assert run_key(baseline) != run_key(old)
    assert run_key(baseline).startswith("reddit|gcn|2|ward|0.52|0.5|3|")


def test_compression_seed_zero_keeps_every_recorded_key() -> None:
    """A compression seed of 0 is what every recorded run used, so its key is
    the old key; any other seed is a different run of the same cell.

    Each cell's compressed graph is built once at fixed seeds and the ten
    training seeds vary training only. Repeating a cell at several compression
    seeds is how draw variance is measured, and those runs share a journal, so
    their keys must differ from each other and from the recorded ones -- while
    the recorded journals keep resuming exactly as before.
    """
    from gnn import run_key

    old = dict(dataset="ogbn-arxiv", arch="gcn", depth=2, matching="random_matching",
               budget_ratio=0.8, mix=1.0, deletion="resistance",
               reweight="inverse_prob", seed=3)
    assert run_key(dict(old, compression_seed=0)) == run_key(old)
    keys = {run_key(dict(old, compression_seed=s)) for s in (1, 2, 3)}
    assert len(keys) == 3 and run_key(old) not in keys


def test_compression_seed_reaches_every_random_draw() -> None:
    """A seed that never reaches a sampler is indistinguishable from a null
    result. Each compression seed must give its own deletion sample, its own
    random-matching schedule and its own Ward projection, and seed 0 must
    reproduce the generators every recorded run used."""
    from gnn import compression_generators

    zero = compression_generators(0)
    assert zero == {"compress": 0, "schedule": 1000, "projection": 0}
    one, two = compression_generators(1), compression_generators(2)
    for field in zero:
        assert len({zero[field], one[field], two[field]}) == 3


def test_the_probit_branch_saturates_at_the_measured_edgeless_accuracy() -> None:
    """Its lower asymptote is a measurement now, not chance.

    The saturating fidelity branch interpolates between `A_ref` and whatever
    accuracy survives with no edges at all. That floor was pinned at `1/K`
    because nothing measured it; measured, it is 22.3x chance on ogbn-arxiv and
    24.2x on Reddit, so a branch anchored at `1/K` is anchored more than an
    order of magnitude too low and every comparison against the logarithm was
    scored against the wrong curve.

    At zero degree the branch must return the floor exactly. That is the whole
    content of "saturating": no graph convolution, no signal-to-noise gain, so
    the model is the edgeless one.
    """
    from two_branch_fit import FORMS

    branch = FORMS["probit"][2]
    cell = {"K": 40, "deg": 0.0, "rV": 0.0, "floor_acc": 0.55812}
    assert branch((0.7115, 0.4, 1.2), (0.5,), cell) == pytest.approx(0.55812)

    # and it must still be the floor a partial reduction departs from, not a
    # value that drifts with the number of classes
    assert branch((0.7115, 0.4, 1.2), (0.5,), dict(cell, K=2)) == pytest.approx(0.55812)


def test_the_edgeless_configuration_imposes_no_ceiling() -> None:
    """Every node is its own cluster, so nothing is tied to anything.

    The arm exists to isolate ONE channel of the two-channel account: it
    removes all propagation fidelity and none of the label ceiling. If the
    ceiling came back as anything but exactly 1.0, the row would be measuring
    both channels at once and could not serve as the fidelity branch's
    asymptote.
    """
    from gnn import build_configuration

    from hgc.reduce import edgeless

    g = stochastic_block(n=120, d=8, seed=3)
    n = g.num_nodes
    y = torch.arange(n) % 4
    masks = {k: torch.zeros(n, dtype=torch.bool) for k in ("train", "valid", "test")}
    masks["train"][:60] = True
    masks["valid"][60:90] = True
    masks["test"][90:] = True
    price = cost.model_cost_fn(cost.M1_PROPOSAL, d_in=g.dim, hidden=16,
                               n_classes=4, depth=2)
    c0 = price(n, g.num_edges, g.dim)

    conf = build_configuration(
        g=g, reduction=edgeless(g), price=price, arch="gcn", d=g.dim, c0=c0,
        floor=price(n, 0, g.dim) / c0, x_dev=g.x, deg_dev=degrees(g), y_dev=y,
        masks_dev=masks, n_classes=4, device=torch.device("cpu"))

    fields = conf["fields"]
    assert fields["ceiling_train"] == pytest.approx(1.0)
    assert fields["ceiling_test"] == pytest.approx(1.0)
    assert fields["n_nodes"] == n and fields["n_edges"] == 0
    assert fields["cluster_max"] == 1
    assert fields["num_contractions"] == 0
    assert fields["num_deletions"] == g.num_edges
    assert fields["achieved_ratio"] == pytest.approx(fields["floor"])
    # every node is isolated once the edges are gone, and the connectivity
    # columns are what stop that being read as a comparable graph
    assert fields["components"] == n
    assert fields["largest_fraction"] == pytest.approx(1.0 / n)
    assert torch.allclose(conf["xc"], g.x)


def test_the_edgeless_arm_cannot_collide_with_a_budgeted_row() -> None:
    """It asked for no budget, so it must not look like one that did.

    The arm is a different kind of object from every other row in a journal:
    nothing was solved for, so `budget_ratio` names no target and `matching`
    named no schedule. If its key could coincide with a budgeted row's, a
    resume would report one as done on the strength of the other, and a later
    analysis grouping rows by budget would fold the fidelity branch's asymptote
    into whichever rung it collided with.
    """
    from gnn import edgeless_identity, run_key

    ident = edgeless_identity(dataset="reddit", arch="gcn", depth=2, seed=3)
    assert ident["budget_ratio"] is None
    assert run_key(ident) == "reddit|gcn|2|edgeless|None|0.0|3|deletion=all"

    budgeted = [
        dict(dataset="reddit", arch="gcn", depth=2, matching=m,
             budget_ratio=b, mix=x, deletion=d, reweight=r, seed=3)
        for m in ("ward", "random", "loukas")
        for b in (0.5034, 0.51, 1.0)
        for x in (0.0, 0.5, 1.0)
        for d in ("redundancy", "resistance")
        for r in ("none", "inverse_prob")
    ]
    assert run_key(ident) not in {run_key(row) for row in budgeted}


def test_journal_conflict_is_detected_for_settings_outside_the_key() -> None:
    """The two budgets share a run key, so something else has to separate them.

    ``budget_on`` cannot go into ``run_key``: the recorded memory journals
    predate the field, so keying on it would give every new memory-budget row a
    different key from the 180 already on disk and re-run all of them. But
    without it a memory-budget row and a runtime-budget row at the same budget,
    mix and seed are the SAME key -- so resuming a memory sweep from a runtime
    journal reports those runs as done and never performs them, and the sweep
    ends reporting successes it did not have. This check is what stands in for
    the key.
    """
    from gnn import check_journal_compatible

    current = dict(budget_on="memory", quotient="mass", hidden=256, dim=128,
                   ward_dim=256, size_cap=None, loukas_k=40, epochs=500,
                   patience=50, lr=0.01, weight_decay=0.0, dropout=0.5,
                   impurity_weight=0.0)

    # a journal from before these fields existed carries none of them, which is
    # the normal state of the earliest recorded journals and must not be
    # reported as a conflict
    assert check_journal_compatible([{"seed": 0}], current) == []

    assert check_journal_compatible([dict(current, seed=0)], current) == []

    other_front = check_journal_compatible(
        [dict(current, budget_on="runtime", seed=0)], current)
    assert len(other_front) == 1 and other_front[0].startswith("budget_on:")

    # a difference anywhere in the set is caught, not just the obvious one
    assert check_journal_compatible(
        [dict(current, hidden=128, seed=0)], current)
    assert check_journal_compatible(
        [dict(current, epochs=150, seed=0)], current)


def test_measured_runtime_price_refuses_a_pre_field_journal() -> None:
    """An absent setting is normally harmless. This one is not.

    A journal written before the ``runtime_price`` field existed was priced by
    the forward-layer model and carries no such field. Under the general rule
    -- a field missing from a row is not a conflict -- such a journal would
    resume silently under the measured step price, which puts a DIFFERENT
    graph at the same budget. The file would then hold two definitions of the
    budget with nothing on disk distinguishing them.

    Only the runtime budget is affected: the memory price is unchanged, and a
    memory sweep must still resume its own journals without complaint.
    """
    from argparse import Namespace

    from gnn import check_runtime_price_resume

    old_journal = [{"seed": 0, "budget_on": "runtime"}]

    measured = Namespace(budget_on="runtime", runtime_price="measured")
    assert check_runtime_price_resume(old_journal, measured) is not None

    # the default price is what those rows were produced under, so it resumes
    layer = Namespace(budget_on="runtime", runtime_price="layer")
    assert check_runtime_price_resume(old_journal, layer) is None

    # the memory budget never used this price and must not be blocked by it
    memory_budget = Namespace(budget_on="memory", runtime_price="measured")
    assert check_runtime_price_resume(old_journal, memory_budget) is None

    # once every row carries the field, resuming is fine again
    stamped = [{"seed": 0, "runtime_price": "measured"}]
    assert check_runtime_price_resume(stamped, measured) is None


# ── which machine a fitted budget describes ─────────────────────────────────
#
# Every budget in this project is a model fitted to one GPU, so "budget 0.52"
# names a different graph on different hardware. The calibration artefacts
# recorded only the file names they were fitted from, which is why these exist.


def test_device_of_reads_a_device_only_when_the_record_names_one() -> None:
    """A CPU-only or unstamped record names no device, and must not guess."""
    from hgc import env

    rtx4060 = {"cuda_available": True,
               "device_name": "NVIDIA GeForce RTX 4060 Laptop GPU"}
    assert env.device_of(rtx4060) == "NVIDIA GeForce RTX 4060 Laptop GPU"

    assert env.device_of({"cuda_available": False, "platform": "Linux"}) is None
    assert env.device_of({}) is None
    assert env.device_of(None) is None


def test_platform_mismatch_is_reported_only_when_both_sides_name_a_device() -> None:
    """Silence on an unknown side; a message, naming both, when they differ.

    An unknown side is the normal state of every artefact written before the
    environment stamp existed, and blocking on it would stop every sweep on the
    machine that wrote them.
    """
    from hgc import env

    rtx4060 = {"device_name": "NVIDIA GeForce RTX 4060 Laptop GPU"}
    cluster = {"device_name": "NVIDIA A100-SXM4-80GB"}

    assert env.mismatch(rtx4060, rtx4060) is None

    msg = env.mismatch(rtx4060, cluster)
    assert msg is not None
    assert "4060" in msg and "A100" in msg

    assert env.mismatch({}, cluster) is None
    assert env.mismatch(rtx4060, {}) is None


def test_a_calibration_fitted_on_another_gpu_is_caught_before_the_sweep() -> None:
    """The fatal path already covers a missing key; a foreign key runs.

    ``gnn.py`` refuses a calibration with no entry for its configuration. A
    calibration carrying the right key from the wrong machine is the more
    dangerous case, because the sweep proceeds and every ``achieved_ratio`` it
    reports belongs to a machine that did not run it.
    """
    from gnn import check_calibration_platform

    rtx4060 = {"device_name": "NVIDIA GeForce RTX 4060 Laptop GPU"}
    cluster = {"device_name": "NVIDIA A100-SXM4-80GB"}

    foreign = check_calibration_platform({"environment": rtx4060}, cluster)
    assert foreign is not None and "A100" in foreign

    assert check_calibration_platform({"environment": rtx4060}, rtx4060) is None

    # a calibration file written before the environment stamp carries no
    # environment, and those must keep working on the machine that wrote them
    assert check_calibration_platform({"datasets": {}}, rtx4060) is None


def test_a_layer_calibration_is_refused_when_every_reading_is_noise() -> None:
    """The aggregate error cannot see per-point noise, and it hid a bad fit.

    ``calibration_products_3090.json`` was fitted on the shared RTX 3090 with
    every one of its 16 readings at 22--34% CV, and passed at 4.9%
    cross-validated error: the readings span sevenfold in ``layer_ms``, so
    noise that would sink a local fit averages out of a global one. The
    acceptance test has to look at the readings, not only at the fit.
    """
    from calibrate import budget_verdict

    quiet = [{"layer_cv": 0.01} for _ in range(16)]
    loud = [{"layer_cv": 0.30} for _ in range(16)]

    assert budget_verdict(quiet, {"verdict": "clean"}) is None

    reason = budget_verdict(loud, {"verdict": "clean"})
    assert reason is not None and "CV" in reason

    # a minority of noisy points is what the existing WARNING is for; it is a
    # median-noise-dominated grid that cannot produce a budget
    mostly_quiet = [{"layer_cv": 0.01}] * 12 + [{"layer_cv": 0.30}] * 4
    assert budget_verdict(mostly_quiet, {"verdict": "clean"}) is None


def test_a_layer_calibration_is_refused_on_a_shared_device() -> None:
    """``platform_check`` refuses success there; the script that prices did not.

    This is the gap that let a budget be produced on a box where all eight GPUs
    were held by other accounts. ``sw_power_cap`` stays out of the serious set
    for the reason it always has: a 350 W board asserts it under its own load.
    """
    from calibrate import budget_verdict

    quiet = [{"layer_cv": 0.01} for _ in range(16)]

    shared = budget_verdict(quiet, {"verdict": "shared_device",
                                    "foreign_on_device": [298933]})
    assert shared is not None and "shared" in shared.lower()

    assert budget_verdict(quiet, {"verdict": "throttled"}) is not None

    # deliberate override, and an absent reading is not a clean one
    assert budget_verdict(quiet, {"verdict": "shared_device"},
                          allow_contended=True) is None
    assert budget_verdict(quiet, None) is None

    # both faults are reported together, so one fix does not hide the other
    both = budget_verdict([{"layer_cv": 0.30}] * 16, {"verdict": "shared_device"})
    assert both is not None and "CV" in both and "shared" in both.lower()


def test_a_calibration_refused_as_a_budget_cannot_price_a_sweep() -> None:
    """The refusal has to travel with the file or it only warns one terminal.

    ``usable_as_budget`` is absent from every calibration written before the
    field existed, and those must keep working on the machine that wrote
    them -- the same convention the environment stamp uses.
    """
    from gnn import check_calibration_usable

    assert check_calibration_usable({"usable_as_budget": True}) is None
    assert check_calibration_usable({}) is None

    refused = check_calibration_usable(
        {"usable_as_budget": False, "refusal": "median CV 29.5%"})
    assert refused is not None and "29.5" in refused

    # a file written before the test existed is judged by its own readings
    # rather than by editing the artefact after the fact
    assert check_calibration_usable(
        {"measurements": [{"layer_cv": 0.01}] * 16}) is None
    stale = check_calibration_usable(
        {"measurements": [{"layer_cv": 0.30}] * 16})
    assert stale is not None and "30.0%" in stale

    # and an explicit pass is not second-guessed by the fallback
    assert check_calibration_usable(
        {"usable_as_budget": True,
         "measurements": [{"layer_cv": 0.30}] * 16}) is None


def test_a_calibration_source_may_be_a_bare_name_or_a_path() -> None:
    """The hardcoded lists were bare names under ``results/``; new ones are not."""
    from calibration_sources import RESULTS, resolve

    assert resolve("gnn_reddit_runtime.json") == RESULTS / "gnn_reddit_runtime.json"
    assert resolve("/tmp/cluster/run.json") == Path("/tmp/cluster/run.json")
    assert resolve("elsewhere/run.json") == Path("elsewhere/run.json")


def test_readings_from_two_machines_are_refused_rather_than_pooled() -> None:
    """A pooled cross-machine fit describes neither machine.

    Its coefficients would land between two platforms and the file would say
    nothing about it, which is the failure this whole check exists to stop.
    """
    from calibration_sources import by_device, refuse_mixed

    rtx4060 = {"environment": {"device_name": "NVIDIA GeForce RTX 4060 Laptop GPU"}}
    cluster = {"environment": {"device_name": "NVIDIA A100-SXM4-80GB"}}

    grouped = by_device({"a.json": rtx4060, "b.json": dict(rtx4060)})
    assert grouped == {"NVIDIA GeForce RTX 4060 Laptop GPU": ["a.json", "b.json"]}
    assert refuse_mixed(grouped) is None

    mixed = by_device({"a.json": rtx4060, "b.json": cluster})
    assert refuse_mixed(mixed) is not None

    # an unstamped source is not evidence of a second machine
    unknown = by_device({"a.json": rtx4060, "b.json": {"rows": []}})
    assert unknown["unknown"] == ["b.json"]
    assert refuse_mixed(unknown) is None


def test_calibrate_memory_fits_the_sources_it_is_given_and_stamps_the_machine(
        tmp_path: Path) -> None:
    """Both halves of the second-machine problem, end to end.

    A source list hardcoded to one machine's files, with no way to redirect it,
    and an output that records no device would make a fit produced on other
    hardware indistinguishable from this one's.
    """
    import json
    import subprocess

    src = tmp_path / "cluster_run.json"
    src.write_text(json.dumps({
        "dataset": "reddit", "hidden": 256,
        "environment": {"cuda_available": True,
                        "device_name": "NVIDIA A100-SXM4-80GB"},
        "rows": [{"arch": "gcn", "depth": 2, "n_nodes": 200000,
                  "n_edges": e, "train_peak_mb": 1000.0 + 1e-5 * e}
                 for e in (0, 20_000_000, 57_000_000)],
    }))
    out = tmp_path / "memory_calibration.json"

    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1]
                             / "scripts" / "calibrate_memory.py"),
         str(src), "--out", str(out)],
        capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr

    blob = json.loads(out.read_text())
    assert blob["sources"] == [str(src)]
    assert "reddit gcn hidden256 depth2" in blob["datasets"]
    assert blob["readings_from"] == {
        "NVIDIA A100-SXM4-80GB": [str(src)]}
    assert blob["environment"]["python"]


def test_a_fit_pooling_two_machines_is_refused_at_the_command_line(
        tmp_path: Path) -> None:
    """The unit rule is only useful if the script actually applies it."""
    import json
    import subprocess

    def source(path: Path, device: str) -> Path:
        path.write_text(json.dumps({
            "dataset": "reddit", "hidden": 256,
            "environment": {"cuda_available": True, "device_name": device},
            "rows": [{"arch": "gcn", "depth": 2, "n_nodes": 200000,
                      "n_edges": e, "train_peak_mb": 1000.0 + 1e-5 * e}
                     for e in (0, 20_000_000, 57_000_000)],
        }))
        return path

    rtx4060 = source(tmp_path / "rtx4060.json", "NVIDIA GeForce RTX 4060 Laptop GPU")
    cluster = source(tmp_path / "cluster.json", "NVIDIA A100-SXM4-80GB")

    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1]
                             / "scripts" / "calibrate_memory.py"),
         str(rtx4060), str(cluster), "--out", str(tmp_path / "out.json")],
        capture_output=True, text=True, check=False)

    assert done.returncode == 2, done.stdout
    assert "more than one machine" in done.stderr
    assert not (tmp_path / "out.json").exists()


def test_calibrate_runtime_fits_the_sources_it_is_given_and_stamps_the_machine(
        tmp_path: Path) -> None:
    """The step model has the same second-machine problem as the memory one."""
    import json
    import subprocess

    src = tmp_path / "cluster_runtime.json"
    src.write_text(json.dumps({
        "dataset": "ogbn-arxiv", "hidden": 256, "dim": 128,
        "nodes": 169343, "edges": 1157799, "budget_on": "runtime",
        "environment": {"cuda_available": True,
                        "device_name": "NVIDIA A100-SXM4-80GB"},
        "rows": [{"arch": "gcn", "depth": 2, "n_nodes": n, "n_edges": m,
                  "step_ms": 5.0 + 1e-4 * n + 1e-5 * m, "seed": 0}
                 for n, m in [(169343, 1157799), (169343, 600000),
                              (120000, 900000), (90000, 400000)]],
    }))
    out = tmp_path / "runtime_calibration.json"

    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1]
                             / "scripts" / "calibrate_runtime.py"),
         str(src), "--out", str(out),
         "--layer-calibration", str(tmp_path / "absent.json")],
        capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr

    blob = json.loads(out.read_text())
    assert blob["sources"] == [str(src)]
    assert blob["readings_from"] == {"NVIDIA A100-SXM4-80GB": [str(src)]}
    assert blob["environment"]["python"]
    assert "ogbn-arxiv gcn hidden256 depth2" in blob["datasets"]


# ── the multi-depth certificate and its depth weights ───────────────────────


def _certificate_pieces(n: int = 60, d: int = 5, n_clusters: int = 12,
                        depth: int = 6, seed: int = 0,
                        x: torch.Tensor | None = None):
    """``(delta_t, e_k)`` for a random graph, partition and signal.

    ``delta_t = ||(I - Q) S^t X||_F`` and ``e_k = ||S^k X - (Q S Q)^k X||_F``,
    both dense and exact, which is only affordable because ``n`` is tiny. The
    two together are what every bound in :func:`hgc.reduce.certificate_weights`
    relates.
    """
    from hgc.reduce import certificate_weights  # noqa: F401  (import guard)

    gen = torch.Generator().manual_seed(seed)
    a = (torch.rand(n, n, generator=gen) < 0.12).double()
    a = torch.triu(a, 1)
    a = a + a.T
    deg = 1.0 + a.sum(1)
    dm = torch.diag(deg.pow(-0.5))
    s = dm @ (a + torch.eye(n, dtype=torch.float64)) @ dm

    part = torch.randint(0, n_clusters, (n,), generator=gen)
    p = torch.zeros(n, n_clusters, dtype=torch.float64)
    for c in range(n_clusters):
        idx = (part == c).nonzero(as_tuple=True)[0]
        if idx.numel():
            p[idx, c] = (deg[idx] / deg[idx].sum()).sqrt()
    p = p[:, p.abs().sum(0) > 0]
    q = p @ p.T
    eye = torch.eye(n, dtype=torch.float64)
    s_hat = q @ s @ q

    if x is None:
        x = torch.randn(n, d, generator=gen, dtype=torch.float64)
    delta = [float(torch.linalg.matrix_norm((eye - q) @ x))]
    e = [0.0]
    sk, shk = eye.clone(), eye.clone()
    for _ in range(depth):
        sk, shk = s @ sk, s_hat @ shk
        delta.append(float(torch.linalg.matrix_norm((eye - q) @ (sk @ x))))
        e.append(float(torch.linalg.matrix_norm(sk @ x - shk @ x)))
    return delta, e, s, q


def test_both_certificate_bounds_hold_and_tight_is_tighter() -> None:
    """The bound the weights are derived from must actually bound the error.

    ``loose`` is what the earliest recorded runs minimised and is still valid;
    ``tight`` is the sharpened bound. Both must hold on every
    depth of every trial, and tight must never exceed loose -- otherwise the
    names are backwards.
    """
    for seed in range(12):
        delta, e, _, _ = _certificate_pieces(seed=seed)
        for k in range(1, len(e)):
            loose = delta[k] ** 2 + k * sum(t**2 for t in delta[:k])
            tight = sum(t**2 for t in delta[:k + 1])
            assert e[k] ** 2 <= tight + 1e-9
            assert tight <= loose + 1e-9


def test_the_two_term_bound_proposed_in_review_is_false() -> None:
    """``e_k^2 <= delta_k^2 + delta_{k-1}^2`` is NOT a valid bound.

    It has been proposed as a sharpening of the thesis's bound, derived from a
    recursion that drops the ``Q S r_{k-1}`` term. It survives random graphs,
    which is why it looks right. It does not
    survive a signal chosen so that ``S X`` lands in the range of ``Q``: that
    forces ``delta_1 = 0`` while leaving ``r_2 = (Q S)^2 (I - Q) X`` non-zero,
    so the depth-2 error exceeds a bound that has just been told the depth-1
    residual vanished.

    This test exists so the proposed bound is not quietly reinstated by someone
    who only tries random inputs.
    """
    _, _, s, q = _certificate_pieces(n=40, n_clusters=8, seed=7)
    n = s.size(0)
    gen = torch.Generator().manual_seed(11)
    y = q @ torch.randn(n, 3, generator=gen, dtype=torch.float64)
    x = torch.linalg.solve(s, y)                      # so that S X = Y in ran(Q)

    delta, e, _, _ = _certificate_pieces(n=40, n_clusters=8, seed=7, x=x)
    assert delta[1] < 1e-9, "the construction must null the depth-1 residual"

    proposed = delta[2] ** 2 + delta[1] ** 2
    assert e[2] ** 2 > proposed * 1.05, (
        f"expected the review's bound to fail: e_2^2={e[2] ** 2:.6g} "
        f"vs proposed {proposed:.6g}")

    # the two bounds actually shipped survive the same construction
    assert e[2] ** 2 <= sum(t**2 for t in delta[:3]) + 1e-9


def test_certificate_weights_collect_their_own_bound() -> None:
    """Each scheme's weights must be the coefficients of its own bound.

    Sum the per-depth bound with ``c_k = 1/||S^k X||^2`` and collect by depth;
    the result has to equal ``sum_t eta_t delta_t^2`` term by term, or the
    stacked signal is weighted by something other than the certificate it
    claims to come from.
    """
    from hgc.reduce import certificate_weights

    norms = [0.9**k for k in range(1, 7)]
    c = [1.0 / v for v in norms]
    depth = len(c)

    loose = certificate_weights(norms, "loose")
    tight = certificate_weights(norms, "tight")
    assert len(loose) == len(tight) == depth + 1

    for t in range(depth + 1):
        want_loose = sum(
            (c[k - 1] if k == t else 0.0) + (k * c[k - 1] if t < k else 0.0)
            for k in range(1, depth + 1))
        want_tight = sum(c[k - 1] for k in range(max(t, 1), depth + 1))
        assert loose[t] == pytest.approx(want_loose)
        assert tight[t] == pytest.approx(want_tight)

    # the deepest snapshot is where the two disagree most: the loose scheme
    # inflates every earlier depth by roughly a factor k and leaves this one
    assert loose[-1] == pytest.approx(tight[-1])
    assert loose[0] > 3 * tight[0]


def test_certificate_weights_reject_an_unknown_scheme() -> None:
    from hgc.reduce import certificate_weights

    with pytest.raises(ValueError, match="scheme must be"):
        certificate_weights([1.0, 2.0], "sharpened")


# ── the deletion sampler and its inclusion probabilities ────────────────────


def test_inclusion_probabilities_sum_to_the_sample_size() -> None:
    """The design is defined by that constraint, so it must hold exactly."""
    from hgc.reduce import inclusion_probabilities

    gen = torch.Generator().manual_seed(3)
    w = torch.rand(500, generator=gen).double() + 1e-3
    for size in (1, 17, 250, 499):
        pi = inclusion_probabilities(w, size)
        assert float(pi.sum()) == pytest.approx(size, rel=1e-6)
        assert bool((pi > 0).all()) and bool((pi <= 1.0).all())

    # degenerate sizes are answered exactly rather than by bisection
    assert float(inclusion_probabilities(w, 0).sum()) == 0.0
    assert bool((inclusion_probabilities(w, w.numel()) == 1.0).all())


def test_inclusion_probabilities_are_monotone_in_the_weight() -> None:
    """A heavier edge is never less likely to be drawn.

    The rule this replaced, ``q (total - score_e) / sum``, was DECREASING in
    the score, which is what let it pass as an inclusion probability while
    describing the wrong sampler.
    """
    from hgc.reduce import inclusion_probabilities

    w = torch.tensor([0.01, 0.5, 1.0, 2.0, 40.0], dtype=torch.float64)
    pi = inclusion_probabilities(w, 2)
    assert bool((pi[1:] >= pi[:-1]).all())
    assert pi[-1] > 0.99, "a dominant weight is drawn almost surely"


def test_inclusion_probabilities_track_the_real_sampler() -> None:
    """Monte-Carlo the actual Gumbel top-k against the approximation.

    The approximation is a conditional-Poisson stand-in for a design with no
    closed form, so this fixes how good it is rather than asserting it is
    exact. Anything much worse than this would make the Horvitz-Thompson
    weights meaningless.
    """
    from hgc.reduce import inclusion_probabilities

    m, size, trials = 40, 12, 6000
    gen = torch.Generator().manual_seed(5)
    w = (torch.rand(m, generator=gen).double() * 3.0 + 0.05)

    hits = torch.zeros(m, dtype=torch.float64)
    logw = w.log()
    for _ in range(trials):
        u = torch.rand(m, generator=gen, dtype=torch.float64)
        g = -torch.log(-torch.log(u + 1e-12) + 1e-12)
        hits[torch.argsort(logw + g, descending=True)[:size]] += 1.0
    empirical = hits / trials

    pi = inclusion_probabilities(w, size)
    err = (pi - empirical).abs()
    assert float(err.max()) < 0.05, f"worst gap {float(err.max()):.4f}"
    assert float(err.mean()) < 0.02, f"mean gap {float(err.mean()):.4f}"


def test_resistance_is_sampled_on_the_keep_side() -> None:
    """Spielman-Srivastava define their sampler by what it KEEPS.

    Scoring ``1/(w R_eff)`` and drawing the DELETED set with it is also
    monotone in ``w R_eff``, so it would not turn the arm into a random
    control, but a fixed-size draw on ``1/s`` is not the complement of one on
    ``s`` and the reproduction has to match the published side.
    """
    from hgc.baselines import resistance_keep_score
    from hgc.reduce import KEEP_WEIGHTED, sparsify

    assert "resistance" in KEEP_WEIGHTED
    assert "redundancy" not in KEEP_WEIGHTED, (
        "this study's own heuristic claims no unbiasedness and stays on the "
        "deletion side")

    g = stochastic_block(n=120, d=8, n_blocks=4, p_in=0.30, p_out=0.02, seed=1)
    score, info = resistance_keep_score(g, dim=40, iters=400)
    assert bool((score > 0).all()), "a keep weight is w_e R_eff, always positive"
    assert info["foster_ratio"] == pytest.approx(1.0, abs=0.05)

    # survivors must concentrate on high w R_eff, the opposite of what the old
    # deletion-weighted scoring produced
    res = sparsify(g, g.num_edges // 2, generator=torch.Generator().manual_seed(0),
                   deletion="resistance", deletion_options={"dim": 40, "iters": 400})
    kept = {tuple(c) for c in res.graph.edge_index.T.tolist()}
    mask = torch.tensor([tuple(c) in kept for c in g.edge_index.T.tolist()])
    assert float(score[mask].mean()) > float(score[~mask].mean())
    assert res.diagnostics["keep_weighted"] == 1.0


def test_keep_prob_is_reported_for_every_scored_strategy() -> None:
    """``inverse_prob`` reweighting depends on it, so it must never be absent."""
    from hgc.reduce import sparsify

    g = stochastic_block(n=100, d=6, n_blocks=4, p_in=0.25, p_out=0.02, seed=2)
    for strategy in ("random", "redundancy"):
        res = sparsify(g, g.num_edges // 3,
                       generator=torch.Generator().manual_seed(0),
                       deletion=strategy)
        assert res.keep_prob is not None
        assert res.keep_prob.numel() == res.graph.num_edges
        assert bool((res.keep_prob > 0).all()) and bool((res.keep_prob <= 1).all())

    # nothing deleted means the strategy never ran, so there is nothing to report
    assert sparsify(g, 0, deletion="redundancy").keep_prob is None


# ── what the machine was doing while a number was measured ──────────────────
#
# A shared server with thirty accounts, eight GPUs and no scheduler can time a
# ladder's arms hours apart against completely different neighbour load. That
# does not fail, it does not look wrong, and it
# quietly destroys the only thing a matched-budget comparison asserts. These
# pin the classification that decides whether a recorded timing may be used.


def _reading(**over) -> dict:
    """A plausible ``contention.sample`` result, overridable field by field."""
    base = {
        "available": True, "sm_clock_mhz": 1860.0, "max_sm_clock_mhz": 2100.0,
        "temperature_c": 64.0, "power_w": 340.0, "util_gpu_pct": 100.0,
        "throttle": ["sw_power_cap"], "foreign_here": [], "foreign_elsewhere": 0,
        "neighbours_busy": 0, "load_average_1m": 1.0,
    }
    base.update(over)
    return base


def test_throttle_bits_decode_and_unknown_bits_survive() -> None:
    """An undecoded bit is exactly the case where the reading matters."""
    from hgc import contention

    assert contention.decode_throttle("0x0000000000000004") == ["sw_power_cap"]
    assert contention.decode_throttle(0x48) == ["hw_slowdown", "hw_thermal_slowdown"]
    assert contention.decode_throttle(0) == []
    assert contention.decode_throttle(None) == []
    assert contention.decode_throttle("") == []
    assert contention.decode_throttle("not a number") == []
    # a bit this table has never heard of is kept, not silently dropped
    assert contention.decode_throttle("0x200") == ["0x200"]


def test_the_power_cap_is_not_treated_as_contention() -> None:
    """The distinction the whole guard rests on.

    A 350 W board under its own sustained load sits in ``sw_power_cap``
    permanently, solo or not, so treating it as contention would condemn every
    run on this hardware and the guard would be turned off within a day. The
    reasons that DO mean the chassis is limiting this board are the thermal
    ones, the hardware slowdowns and ``sync_boost`` -- that last one most
    explicitly, since it slaves this GPU's clock to another in the same box.
    """
    from hgc import contention

    assert "sw_power_cap" not in contention.SERIOUS_REASONS
    assert "gpu_idle" not in contention.SERIOUS_REASONS
    assert "applications_clocks_setting" not in contention.SERIOUS_REASONS
    assert {"hw_thermal_slowdown", "sw_thermal_slowdown", "hw_slowdown",
            "hw_power_brake_slowdown", "sync_boost"} == set(contention.SERIOUS_REASONS)
    assert contention.SERIOUS_REASONS <= set(contention.THROTTLE_REASONS.values())


def test_no_reading_is_unknown_and_never_clean() -> None:
    """``unknown`` and ``clean`` must not be collapsed.

    A CPU run, a missing ``nvidia-smi`` and a driver that refused the query all
    land here. Reporting them as clean would let a sweep with no guard at all
    claim it had been checked.
    """
    from hgc import contention

    assert contention.summarise([])["verdict"] == "unknown"
    blind = contention.summarise([{"available": False, "reason": "no CUDA device"}])
    assert blind["verdict"] == "unknown"
    assert "no CUDA device" in blind["reason"]


def test_a_quiet_device_reads_clean_and_reports_the_achieved_clock() -> None:
    from hgc import contention

    report = contention.summarise([_reading(), _reading(sm_clock_mhz=1845.0)])
    assert report["verdict"] == "clean"
    # the number worth regressing step time against later: achieved over
    # nameplate, not the nameplate the environment record already carries
    assert report["sm_clock_frac"] == pytest.approx(1852.5 / 2100.0)
    assert report["throttle_serious"] == []


def test_a_neighbour_on_the_same_device_ends_the_measurement() -> None:
    """Sharing SMs and memory bandwidth is not a degree of contention."""
    from hgc import contention

    report = contention.summarise([
        _reading(),
        _reading(foreign_here=[{"pid": 298934, "used_mb": 12818.0}]),
    ])
    assert report["verdict"] == "shared_device"
    assert report["foreign_on_device"] == [298934]


def test_a_chassis_throttle_outranks_an_unstable_clock() -> None:
    """The verdicts are ordered by what they cost the analysis, not by severity
    of the underlying hardware event."""
    from hgc import contention

    report = contention.summarise([
        _reading(throttle=["sw_power_cap", "hw_thermal_slowdown"]),
        _reading(sm_clock_mhz=1200.0),
    ])
    assert report["verdict"] == "throttled"
    assert report["throttle_serious"] == ["hw_thermal_slowdown"]
    assert "sw_power_cap" in report["throttle_seen"]


def test_a_clock_that_moves_within_one_run_is_unstable() -> None:
    """1.0% is this project's reproducibility across five sessions; a run whose
    own clock moves by more than three cannot support that."""
    from hgc import contention

    steady = contention.summarise([_reading(sm_clock_mhz=1860.0),
                                   _reading(sm_clock_mhz=1850.0)])
    assert steady["verdict"] == "clean"

    moved = contention.summarise([_reading(sm_clock_mhz=1860.0),
                                  _reading(sm_clock_mhz=1500.0)])
    assert moved["verdict"] == "unstable"
    assert moved["sm_clock_spread"] > contention.CLOCK_SPREAD_TOLERANCE


def test_a_neighbourhood_that_changes_under_a_run_is_unstable() -> None:
    """The drift signature: the run began in one machine and ended in another.

    Nothing about this run's own device changed -- same clock, same
    temperature, no throttle. What changed is the rest of the chassis, which is
    what makes this run incomparable with the one before it.
    """
    from hgc import contention

    report = contention.summarise([_reading(neighbours_busy=0),
                                   _reading(neighbours_busy=6)])
    assert report["verdict"] == "unstable"
    assert report["neighbourhood_changed"] is True
    assert report["neighbours_busy_max"] == 6


def test_an_idle_sample_describes_the_governor_and_not_the_run() -> None:
    """The defect the first real run through this module exposed.

    A short run leaves the device idle between phases. A laptop GPU parks its
    clocks there and flickers its thermal governor, so samples taken in the gaps
    read a 52% clock spread and ``sw_thermal_slowdown`` off a card at 58 C
    drawing 27 W. Judging clocks and throttle reasons over those samples
    condemns every short run on the evidence of an idle one.
    """
    from hgc import contention

    idle = [_reading(util_gpu_pct=0.0, sm_clock_mhz=1170.0, power_w=27.0,
                     throttle=["sw_thermal_slowdown"]),
            _reading(util_gpu_pct=3.0, sm_clock_mhz=1890.0, power_w=28.0)]
    report = contention.summarise(idle)
    assert report["verdict"] == "unknown", "an idle sample is not evidence"
    assert report["busy_samples"] == 0
    assert "utilisation" in report["reason"]

    # one sample that did catch the workload is judged on its own merits, and
    # the idle readings around it do not drag the clock spread with them
    caught = contention.summarise(idle + [_reading(sm_clock_mhz=1860.0)])
    assert caught["verdict"] == "clean"
    assert caught["busy_samples"] == 1
    assert caught["throttle_seen"] == ["sw_power_cap"]
    assert caught["samples"] == 3

    # but a neighbour holding the device is read from every sample, busy or not
    shared = contention.summarise(
        [_reading(util_gpu_pct=0.0, foreign_here=[{"pid": 7, "used_mb": 1.0}])])
    assert shared["verdict"] == "shared_device"


def test_a_board_power_limit_that_moves_is_a_change_of_machine() -> None:
    """Found on the RTX 4060 Laptop GPU, which was calibrated at 35 W.

    That card enforces 35 W of a possible 140 W on battery and in a balanced
    power profile, and ``--query-gpu=power.limit`` reports ``[N/A]`` for it, so
    the environment record names no limit at all. A ladder half-measured on
    battery and half on mains is two machines, and until this field existed
    nothing in a journal could show it.
    """
    from hgc import contention

    steady = contention.summarise([_reading(power_limit_w=35.0),
                                   _reading(power_limit_w=35.0)])
    assert steady["verdict"] == "clean"
    assert steady["power_limit_w"] == 35.0
    assert "power_limit_w_seen" not in steady

    moved = contention.summarise([_reading(power_limit_w=35.0),
                                  _reading(power_limit_w=55.0)])
    assert moved["verdict"] == "unstable"
    assert moved["power_limit_w_seen"] == [35.0, 55.0]


def test_a_constant_throttle_is_distinguishable_from_an_intermittent_one() -> None:
    """Presence sets the verdict; the fraction is what analysis needs.

    A reason asserted in every sample is a permanent condition of the machine.
    It biases every run equally and therefore survives a ratio. One that came
    and went under a single run does not, and the two must be told apart when
    the journals are mined.
    """
    from hgc import contention

    report = contention.summarise([
        _reading(throttle=["sw_power_cap", "hw_thermal_slowdown"]),
        _reading(throttle=["sw_power_cap"]),
        _reading(throttle=["sw_power_cap"]),
        _reading(throttle=["sw_power_cap"]),
    ])
    assert report["verdict"] == "throttled"
    assert report["throttle_fraction"]["sw_power_cap"] == 1.0
    assert report["throttle_fraction"]["hw_thermal_slowdown"] == 0.25


def test_the_guard_cannot_abort_a_sweep() -> None:
    """A guard that can end a fourteen-hour run is worse than no guard."""
    from hgc import contention

    disabled = contention.Watcher(None, enabled=False)
    disabled.start()
    disabled.stop()
    assert disabled.report["verdict"] == "unknown"
    with disabled:
        pass

    def explode(_device=None):
        raise RuntimeError("nvidia-smi went away")

    watcher = contention.Watcher(None, interval_s=0.5, enabled=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(contention, "sample", explode)
        with watcher:
            pass
    assert watcher.report["verdict"] == "unknown"

    # start and stop are idempotent: a sweep that stops twice must not hang
    twice = contention.Watcher(None, enabled=False)
    twice.start(); twice.start(); twice.stop(); twice.stop()


def test_format_report_says_what_went_wrong() -> None:
    from hgc import contention

    line = contention.format_report(contention.summarise([
        _reading(foreign_here=[{"pid": 42, "used_mb": 1.0}])]))
    assert "shared_device" in line and "42" in line
    assert "unknown" in contention.format_report({"verdict": "unknown"})


# ── streaming a dataset too large to hold as text ───────────────────────────
#
# ogbn-products' feature member is 2.45M rows of 100 floats. The two older
# loaders decompress a whole member and decode it before parsing a single
# number, which needs more memory than the machine this project calibrates on
# has. The replacement reads bounded chunks, and its one real hazard is a chunk
# boundary landing mid-row: splice two numbers together and the result still
# parses, silently, into a shorter array of wrong values.


def _csv(rows: list[list[float]], trailing_newline: bool = True) -> bytes:
    text = "\n".join(",".join(repr(v) for v in row) for row in rows)
    return (text + "\n" if trailing_newline else text).encode()


def test_streamed_rows_survive_a_boundary_in_every_position() -> None:
    """Exhaustive over chunk size, because one bad size is the whole bug.

    Every chunk size from one byte upward puts the split somewhere different:
    between rows, between fields, and inside a number. All must agree with the
    naive parse.
    """
    import io as _io
    import numpy as np
    import datasets as ds

    rows = [[float(10 * i + j) for j in range(3)] for i in range(17)]
    blob = _csv(rows)
    want = np.array(rows, dtype=np.float32)

    original = ds._CHUNK
    try:
        for size in range(1, len(blob) + 3):
            ds._CHUNK = size
            got = ds._stream_rows(_io.BytesIO(blob), len(rows), 3, np.float32)
            assert np.array_equal(got, want), f"chunk size {size} parsed wrongly"
    finally:
        ds._CHUNK = original


def test_a_member_with_no_trailing_newline_keeps_its_last_row() -> None:
    """An off-by-one here loses exactly one node, and nothing downstream says so."""
    import io as _io
    import numpy as np
    import datasets as ds

    rows = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    for trailing in (True, False):
        got = ds._stream_rows(_io.BytesIO(_csv(rows, trailing)), 3, 2, np.float32)
        assert np.array_equal(got, np.array(rows, dtype=np.float32))


def test_a_wrong_row_count_is_an_error_and_not_a_short_array() -> None:
    """Silence here would hand the pipeline a partly-uninitialised array."""
    import io as _io
    import numpy as np
    import pytest as _pytest
    import datasets as ds

    blob = _csv([[1.0, 2.0], [3.0, 4.0]])
    with _pytest.raises(ValueError, match="expected"):
        ds._stream_rows(_io.BytesIO(blob), 3, 2, np.float32)
    with _pytest.raises(ValueError, match="more than"):
        ds._stream_rows(_io.BytesIO(blob), 1, 2, np.float32)


def test_a_two_directional_edge_list_collapses_to_the_project_convention() -> None:
    """The trap ogbn-products actually sets.

    OGB ships the graph with both directions present, so a loader that trusted
    the file would report twice this project's edge count and halve every
    achieved budget ratio.
    """
    import datasets as ds

    both = torch.tensor([[0, 1, 1, 2, 2, 0, 3],
                         [1, 0, 2, 1, 0, 2, 3]])
    out = ds._undirected(both, n=4)
    assert out.size(1) == 3, "expected {0,1}, {1,2}, {0,2}"
    assert bool((out[0] < out[1]).all()), "not stored row < col"
    assert set(map(tuple, out.t().tolist())) == {(0, 1), (1, 2), (0, 2)}
    # the (3,3) self-loop is gone: degrees include the self-loop by construction
    # of S, so carrying one in edge_index would count it twice
