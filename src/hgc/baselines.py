"""Reproduced external baselines, kept separate from the proposed method.

These are prior art, deliberately in their own module. ``reduce.py`` owns this
thesis's own compressor, and mixing a reproduction of published work into the
same file blurs exactly the boundary the novelty discussion has to defend.

Two deviations from the published algorithms are made here on purpose, because
the budget contract requires them. Both must travel with any reported number:

*   Effective-resistance sampling is done WITHOUT replacement, so the surviving
    edge count is exact. Spielman and Srivastava sample with replacement and
    accept a random edge count, which cannot be matched to a resource budget to
    four decimals. What runs here is therefore a fixed-size draw with
    probability proportional to ``w_e R_eff(e)`` -- Gumbel top-k, which is
    successive (Plackett-Luce) sampling without replacement -- with
    Horvitz-Thompson reweighting from the approximate inclusion probabilities of
    :func:`hgc.reduce.inclusion_probabilities`.

    **Name it accordingly.** It is a fixed-size effective-resistance PPSWOR
    sampler, not "the Spielman-Srivastava sampler": their sampling importance is
    reproduced exactly, their sampling design is not. Calling it a reproduction
    of the design is the same error as reproducing a ranking and claiming the
    distribution.
*   The preserved subspace for local variation is taken as the ``k`` LARGEST
    eigenvectors of ``S`` rather than the ``k`` smallest of the combinatorial
    Laplacian. It is the same subspace up to normalisation, and the largest end
    converges under LOBPCG without preconditioning where the smallest end of a
    combinatorial Laplacian does not.
*   DSpar (Liu et al., TMLR 2023) carries the effective-resistance arm's
    deviation: its keep weight ``1/d_u + 1/d_v`` is the paper's and the official
    code's exactly, its with-replacement ``Q``-draw design is replaced by the
    same fixed-size PPSWOR with Horvitz-Thompson repair. See
    :func:`dspar_keep_score`.

The heavy-edge and algebraic-distance coarseners follow Loukas's reference
library (graph-coarsening, commit 1d7aad0) and deviate from it in two places,
both of which must travel with any reported number:

*   **Ties are broken uniformly at random** by a seeded generator. The
    reference sorts with numpy's unstable ``argsort``, which breaks ties
    arbitrarily and by edge-list layout. It matters more than it sounds:
    heavy-edge's first level on an unweighted graph is ALL ties.
*   **Algebraic distance drops the reference's ``1e-6`` floor** on squared
    gaps by default. The test vectors start at ``1/sqrt(N)``, so the floor's
    effect grows with the graph. Measured on ogbn-arxiv's first level:
    **99.99%** of edges fall under it (median squared gap
    3.3e-10), so the reference's JC is, on this data, its tie-break -- a random
    matching. Keeping the floor would hand the comparison a handicapped
    baseline. ``floor=1e-6`` reproduces it.
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

from .metrics import edge_blocks
from .propagate import Graph
from .reduce import _ReplaySchedule

__all__ = ["effective_resistance", "resistance_keep_score",
           "preserved_subspace", "local_variation_cost", "LoukasSchedule",
           "RandomMatchingSchedule", "heavy_edge_proximity", "dspar_keep_score",
           "algebraic_distance", "HeavyEdgeSchedule", "AlgebraicJCSchedule"]


#: Element budget for the per-edge blocks in this module, a quarter of
#: ``metrics``'s default. Everything here is float64 -- the Laplacian solve has
#: to be, on a singular system -- so a block of ``1 << 26`` elements is a 537 MB
#: temporary, and three of them are live at once inside the resistance readout.
#: Measured on Reddit: the default budget peaks at 5239 MiB of an 8 GB card,
#: leaving too little for the rest of a sweep configuration; this setting peaks
#: at a little over half that. The solve costs 78 s either way, so the extra
#: block iterations are free. The arithmetic is identical at any block size.
_F64_BLOCK_ELEMS = 1 << 24


def _edge_weights(g: Graph) -> Tensor:
    return (torch.ones(g.num_edges, dtype=torch.float64) if g.edge_weight is None
            else g.edge_weight.double())


def _laplacian_matvec(g: Graph, w: Tensor, deg: Tensor, x: Tensor) -> Tensor:
    """``L x`` for the COMBINATORIAL Laplacian, without materialising ``L``.

    ``L = D - A``. Done by scatter rather than by a sparse product so that no
    ``|E| x k`` intermediate is ever created: the per-edge gather is blocked.
    """
    out = deg.unsqueeze(1) * x
    row, col = g.edge_index
    k = int(x.size(1))
    blocks = edge_blocks(g.num_edges, k, _F64_BLOCK_ELEMS)
    for lo in blocks:
        hi = lo + blocks.step
        r, c = row[lo:hi], col[lo:hi]
        wb = w[lo:hi].unsqueeze(1)
        out.index_add_(0, r, -wb * x[c])
        out.index_add_(0, c, -wb * x[r])
    return out


def _component_labels(g: Graph) -> Tensor:
    """Connected-component id per node, by pointer jumping."""
    parent = torch.arange(g.num_nodes, dtype=torch.int64)
    row, col = g.edge_index
    for _ in range(64):
        nxt = parent.clone()
        nxt.scatter_reduce_(0, row, parent[col], reduce="amin")
        nxt.scatter_reduce_(0, col, parent[row], reduce="amin")
        nxt = torch.minimum(nxt, nxt[nxt])
        if torch.equal(nxt, parent):
            break
        parent = nxt
    _, labels = torch.unique(parent, return_inverse=True)
    return labels


def _project_out_nullspace(x: Tensor, labels: Tensor, n_comp: int) -> Tensor:
    """Remove the per-component constant, which spans the Laplacian's kernel.

    Scratch tensors are pinned to ``x.device`` explicitly. Without it they
    default to CPU, which only ever matched ``labels`` by coincidence when
    every caller ran on CPU; a caller that scores on ``cuda`` while the graph
    itself was built on the CPU -- exactly what a GPU sweep does -- raises a
    device-mismatch ``RuntimeError`` inside ``index_add_`` instead.
    """
    size = torch.zeros(n_comp, dtype=x.dtype, device=x.device).index_add_(
        0, labels, torch.ones(labels.numel(), dtype=x.dtype, device=x.device))
    total = torch.zeros(n_comp, x.size(1), dtype=x.dtype, device=x.device).index_add_(
        0, labels, x)
    return x - (total / size.unsqueeze(1)).index_select(0, labels)


def effective_resistance(g: Graph, *, dim: int = 50, iters: int = 500,
                         tol: float = 1e-6, device=None,
                         generator: torch.Generator | None = None
                         ) -> tuple[Tensor, dict[str, float]]:
    """Approximate ``R_eff`` per edge by the Spielman-Srivastava projection.

    ``R_eff(u,v) = (e_u - e_v)^T L^+ (e_u - e_v)``. Computing ``L^+`` is
    hopeless at this scale, so project: draw a ``dim x m`` random sign matrix
    ``Q``, solve ``L X = B^T W^{1/2} Q^T`` once for all ``dim`` columns, and
    read ``R_eff(u,v) = ||X_u - X_v||^2``. The Johnson-Lindenstrauss lemma makes
    the error ``O(1/sqrt(dim))`` uniformly over edges.

    The solve is Jacobi-preconditioned conjugate gradient on the singular
    Laplacian, with the per-component constant projected out of both the
    right-hand side and the iterate, which is what makes a singular system
    well-posed here.

    Returns the resistances and a diagnostics dict. REPORT the residual: a
    poorly converged solve produces plausible-looking resistances that violate
    Foster's theorem, and nothing downstream would notice.

    ``foster_ratio`` is that check, run on the real graph rather than only in
    the test suite: Foster's theorem fixes ``sum_e w_e R_eff(e) = n - c``
    exactly, so the ratio of the achieved sum to ``n - c`` is 1 for a converged
    solve on any graph whatsoever, with no tolerance to tune and no reference
    implementation to disagree with. It costs one reduction over a vector this
    function has already built. Carry it into whatever journals the run.

    It is an AGGREGATE CONSISTENCY CHECK, not a convergence certificate, and
    must be described as one: the identity constrains a single scalar, so
    per-edge errors can cancel within it. A ratio far from 1 proves the solve
    is bad; a ratio at 1 is necessary and not sufficient. Report the residual
    and the iteration count beside it, which is why both are returned.
    """
    m, n = g.num_edges, g.num_nodes
    if m == 0:
        return torch.zeros(0, dtype=torch.float64), {
            "residual": 0.0, "iterations": 0.0, "dim": float(dim),
            "components": float(n), "foster_ratio": float("nan")}

    dev = torch.device(device) if device is not None else g.edge_index.device
    row, col = g.edge_index[0].to(dev), g.edge_index[1].to(dev)
    g_dev = Graph(torch.stack([row, col]), g.x, n, None, None)
    w = _edge_weights(g).to(dev)
    deg = torch.zeros(n, dtype=torch.float64, device=dev)
    deg.index_add_(0, row, w).index_add_(0, col, w)

    labels = _component_labels(g).to(dev)
    n_comp = int(labels.max()) + 1

    # right-hand side: Y^T = B^T W^{1/2} Q^T, accumulated one edge block at a
    # time so the dim x m sign matrix is never materialised (11 GB on Reddit)
    rhs = torch.zeros(n, dim, dtype=torch.float64, device=dev)
    sqrt_w = w.sqrt()
    blocks = edge_blocks(m, dim, _F64_BLOCK_ELEMS)
    for lo in blocks:
        hi = min(lo + blocks.step, m)
        signs = torch.randint(0, 2, (hi - lo, dim), generator=generator,
                              dtype=torch.float64) * 2.0 - 1.0
        block = signs.to(dev) * sqrt_w[lo:hi].unsqueeze(1)
        rhs.index_add_(0, row[lo:hi], block)
        rhs.index_add_(0, col[lo:hi], -block)
    rhs /= dim ** 0.5
    # 458 MB on Reddit, and the sketch is spent -- everything below reads `w`
    # itself. Holding it through the whole solve is pure peak for nothing.
    del sqrt_w, block, signs
    rhs = _project_out_nullspace(rhs, labels, n_comp)

    # Jacobi-preconditioned CG on L x = rhs
    minv = 1.0 / deg.clamp_min(1e-30)
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    z = minv.unsqueeze(1) * r
    p = z.clone()
    rz = (r * z).sum(0)
    rhs_norm = torch.linalg.vector_norm(rhs, dim=0).clamp_min(1e-30)
    used, rel = 0, float("inf")
    for used in range(1, iters + 1):
        ap = _laplacian_matvec(g_dev, w, deg, p)
        ap = _project_out_nullspace(ap, labels, n_comp)
        alpha = rz / (p * ap).sum(0).clamp_min(1e-30)
        x = x + alpha.unsqueeze(0) * p
        r = r - alpha.unsqueeze(0) * ap
        rel = float((torch.linalg.vector_norm(r, dim=0) / rhs_norm).max())
        if rel < tol:
            break
        z = minv.unsqueeze(1) * r
        rz_new = (r * z).sum(0)
        p = z + (rz_new / rz.clamp_min(1e-30)).unsqueeze(0) * p
        rz = rz_new

    res = torch.empty(m, dtype=torch.float64, device=dev)
    blocks = edge_blocks(m, dim, _F64_BLOCK_ELEMS)
    for lo in blocks:
        hi = lo + blocks.step
        res[lo:hi] = ((x[row[lo:hi]] - x[col[lo:hi]]) ** 2).sum(1)

    res = res.cpu().clamp_min(0.0)
    foster = float((_edge_weights(g) * res).sum()) / max(n - n_comp, 1)
    return res, {
        "residual": rel, "iterations": float(used), "dim": float(dim),
        "components": float(n_comp), "foster_ratio": foster}


def resistance_keep_score(g: Graph, device=None, **options
                          ) -> tuple[Tensor, dict[str, float]]:
    """KEEP weight for effective-resistance sparsification: ``w_e R_eff(e)``.

    Spielman and Srivastava keep an edge with probability proportional to
    ``w_e R_eff(e)``, so that is what this returns, and :func:`hgc.reduce.sparsify`
    samples the SURVIVORS with it rather than sampling the deletions with its
    reciprocal.

    That distinction is the whole fidelity of the reproduction. Returning
    ``1/(w_e R_eff(e))`` and drawing the DELETED set with it would give an
    ordering that is also monotone in ``w_e R_eff`` -- a bridge would still be
    deleted last -- so the arm would not look like a random control, but a
    fixed-size Gumbel top-k draw on ``1/s`` is not the complement of one on
    ``s``, and the published method is defined on the keep side. An arm that is
    presented as a reproduction has to reproduce the sampling distribution, not
    merely the ranking.

    The solver's diagnostics are returned ALONGSIDE the weights rather than
    discarded, because a sparsifier is only as trustworthy as the solve behind
    it and a sweep that keeps no record of the residual cannot tell a converged
    arm from an expensive random control after the fact. ``options`` reaches
    :func:`effective_resistance` unchanged, so ``dim``, ``iters`` and ``tol``
    are settable from the sweep that has to live with them.
    """
    res, info = effective_resistance(
        g, device=device, generator=torch.Generator().manual_seed(0), **options)
    return (_edge_weights(g) * res).clamp_min(1e-12), info


def dspar_keep_score(g: Graph, device=None, **options
                     ) -> tuple[Tensor, dict[str, float]]:
    """KEEP weight for DSpar: ``1/d_u + 1/d_v`` (Liu et al., TMLR 2023).

    The degree is the plain COUNT of each endpoint's edges in ``A`` -- no
    self-loop and no edge weight -- which is what the official implementation
    computes (``torch_geometric.utils.degree`` over the edge list; checked
    against warai-0toko/DSpar_tmlr, commit 4b71f37). It is the Lovasz bound on
    effective resistance that the paper samples with instead of ``R_eff``.
    Defined on the keep side like the resistance arm, and sampled there.

    The same deviation as the resistance arm travels with it: the paper draws
    ``Q`` edges with replacement and reweights by multiplicity, which gives a
    random edge count; this is a fixed-size draw without replacement with
    Horvitz-Thompson weights from approximate inclusion probabilities. Name it
    "fixed-size degree-importance PPSWOR (DSpar's weight)", not "DSpar".
    """
    if g.num_edges == 0:
        return torch.zeros(0, dtype=torch.float64), {}
    row, col = g.edge_index
    deg = (torch.bincount(row, minlength=g.num_nodes)
           + torch.bincount(col, minlength=g.num_nodes)).double()
    score = 1.0 / deg[row] + 1.0 / deg[col]
    return score, {"dspar_min_degree": float(deg[deg > 0].min())}


def preserved_subspace(g: Graph, k: int = 40, iters: int = 200,
                       device=None) -> tuple[Tensor, float]:
    """The ``k`` leading eigenvectors of ``S``, as the preserved subspace.

    Loukas states the guarantee for the ``k`` smallest eigenvectors of the
    combinatorial Laplacian. Those span the same low-frequency subspace as the
    ``k`` largest of ``S = D^-1/2 (A+I) D^-1/2`` up to the normalisation, and
    the largest end converges under LOBPCG without a preconditioner where the
    smallest end of a combinatorial Laplacian does not. The substitution is a
    documented deviation and belongs in threats to validity.

    Returns the subspace and the achieved residual. A subspace that did not
    converge produces merge costs that look entirely reasonable, so the
    residual has to be recorded and reported.

    ``torch.lobpcg`` additionally REQUIRES roughly ``n >= 3k`` (checked
    exactly as ``m < 3 * n`` inside the solver, where its ``m`` is this
    function's node count and its ``n`` is this function's ``k``) and raises
    ``ValueError`` otherwise, so ``k`` is clamped to ``n // 3`` as well as to
    ``n``. This is a genuine fidelity deviation, not bookkeeping: Loukas's
    guarantee is stated for a ``k``-dimensional preserved subspace, and a
    caller that requested ``k`` and silently receives fewer columns is
    scoring merges against a weaker basis than it asked for -- degrading
    that way, loudly reported through the returned width, beats raising
    through a multilevel schedule that walks down through this range one
    coarsening level at a time. With the default ``k = 40`` the clamp binds
    below ``120`` nodes, and below ``3`` nodes no positive ``k`` satisfies
    the solver's requirement at all, so this still raises there -- a
    graph that small has nothing left to coarsen anyway. Both tested
    datasets (169k and 233k nodes) are between four and five orders of
    magnitude above where this clamp binds, so the deviation is real but
    unreached in every reported experiment.
    """
    from .propagate import normalised_adjacency

    n = g.num_nodes
    k = max(1, min(k, n // 3))
    dev = torch.device(device) if device is not None else g.x.device
    s = normalised_adjacency(Graph(g.edge_index, g.x.double(), n,
                                   None if g.edge_weight is None
                                   else g.edge_weight.double(),
                                   g.self_loop)).to(dev)
    gen = torch.Generator(device="cpu").manual_seed(0)
    x0 = torch.randn(n, k, dtype=torch.float64, generator=gen).to(dev)
    values, vectors = torch.lobpcg(s, k=k, X=x0, largest=True, niter=iters)

    resid = torch.sparse.mm(s, vectors) - vectors * values.unsqueeze(0)
    residual = float(torch.linalg.matrix_norm(resid) /
                     max(float(torch.linalg.matrix_norm(vectors)), 1e-30))
    return vectors.cpu(), residual


def local_variation_cost(g: Graph, subspace: Tensor) -> Tensor:
    """Loukas's edge-based local-variation cost, per edge.

    For a contraction set ``C``, the cost is
    ``|| (I - Pi_C) x_C ||^2_{L_C} / (|C| - 1)``. For an edge ``C = {u, v}`` the
    projection leaves ``(delta/2)(1, -1)`` with ``delta = x_u - x_v``, and the
    local Laplacian is ``[[d_u, -w], [-w, d_v]]``, so
    ``(1,-1) L_C (1,-1)^T = d_u + d_v + 2w`` and

        cost(e) = ||A_u - A_v||^2 (d_u + d_v + 2 w_e) / 4

    summed over the preserved columns.

    Worth noting beside this: the multi-depth Ward increment in
    :func:`hgc.reduce._merge_score` has the same shape -- a weighted squared
    difference of a signal at the two endpoints. The two differ in the signal
    (leading eigenvectors against stacked propagated snapshots) and in the
    weight (local Laplacian against degree), not in form.

    Degrees here EXCLUDE the self-loop, matching the combinatorial Laplacian
    this cost is derived from rather than :func:`hgc.propagate.degrees`.
    """
    m = g.num_edges
    if m == 0:
        return torch.zeros(0, dtype=torch.float64)

    row, col = g.edge_index
    w = _edge_weights(g)
    deg = torch.zeros(g.num_nodes, dtype=torch.float64)
    deg.index_add_(0, row, w).index_add_(0, col, w)

    a = subspace.double()
    k = int(a.size(1))
    diff = torch.empty(m, dtype=torch.float64)
    blocks = edge_blocks(m, k, _F64_BLOCK_ELEMS)
    for lo in blocks:
        hi = lo + blocks.step
        diff[lo:hi] = ((a[row[lo:hi]] - a[col[lo:hi]]) ** 2).sum(1)

    return diff * (deg[row] + deg[col] + 2.0 * w) / 4.0


class _LevelSchedule(_ReplaySchedule):
    """A merge stream produced one LEVEL at a time.

    Shared by the Loukas baseline and the random-matching control, which differ
    only in how a level orders its candidate edges. Everything else -- lazy
    level building, the queue of accepted-but-unapplied pairs, cap rejection on
    application, and termination -- is identical, and asserting it twice is how
    two arms of the same comparison drift apart.

    A subclass implements :meth:`_build_level` only: order the current coarse
    graph's edges however it likes, accept a greedy matching under
    ``size_cap``, append the pairs to ``self._pending`` in ORIGINAL node
    indices, and set ``self._done`` when its source of levels is spent.
    """

    def __init__(self, g: Graph, size_cap: int, quotient: str = "unit") -> None:
        super().__init__(g, size_cap, quotient)
        self._pending: list[tuple[int, int]] = []   # accepted, not yet emitted
        self._done = False

    @property
    def exhausted(self) -> bool:
        return self._done and not self._pending

    def _build_level(self) -> None:
        """Queue one level's accepted matching onto ``self._pending``."""
        raise NotImplementedError

    def _queue_matching(self, order: Tensor, coarse: Graph, assignment: Tensor,
                        n_c: int) -> int:
        """Accept a greedy matching over ``coarse``'s edges in ``order``.

        The one step every level-structured schedule shares, and the reason it
        lives here once: the arms of a comparison differ ONLY in ``order``, so
        the acceptance rule must be literally the same code. Returns how many
        pairs were queued onto ``self._pending``.

        Each pair is queued as a representative ORIGINAL node per coarse node,
        so events stay in the index space the inherited replay expects. The
        representative is chosen with ``scatter_reduce_(reduce="amin")`` rather
        than ``scatter_``: ``assignment`` always has duplicate indices -- that
        is what a cluster is -- and plain ``scatter_`` leaves the winner among
        duplicate writers undefined, which would make the merge events
        nondeterministic across runs. Any member is correct, since ``_advance``
        re-finds the union-find root; what matters is that the same one is
        picked every time.

        The cap is checked BEFORE either endpoint is marked used. The matching
        is greedy by ``order`` alone, so without that a cap-illegal pair early
        in the order could consume a node that was the only route to a legal
        pair later -- leaving the level's queued matching cap-illegal while a
        legal pairing existed among the same coarse edges, and ``exhausted``
        would then go true with legal merges still on the table.
        ``self._size`` already reflects every merge applied through earlier
        levels; this level's own queued pairs are node-disjoint by
        construction, so none of them can move another's sizes before
        ``_advance`` applies it.
        """
        rep = torch.full((n_c,), self.graph.num_nodes, dtype=torch.int64)
        rep.scatter_reduce_(
            0, assignment, torch.arange(self.graph.num_nodes, dtype=torch.int64),
            reduce="amin")

        used = torch.zeros(n_c, dtype=torch.bool)
        row, col = coarse.edge_index
        accepted = 0
        for e in order.tolist():
            a, b = int(row[e]), int(col[e])
            if used[a] or used[b]:
                continue
            ra, rb = self._find(int(rep[a])), self._find(int(rep[b]))
            if self._size[ra] + self._size[rb] > self.size_cap:
                continue
            used[a] = used[b] = True
            self._pending.append((int(rep[a]), int(rep[b])))
            accepted += 1
        return accepted

    def _advance(self, k: int) -> int:
        """Extend the merge list toward ``k`` events. Returns what was reached.

        Termination has to key off events that actually APPLY, not events a
        level queued. ``_build_level`` accepts a matching from the coarse
        graph's edges, and every one of those pairs can then be rejected here
        for exceeding the cap (or, defensively, for already sharing a cluster).
        If that happened and the loop noticed only "is ``_pending`` empty", it
        would go straight back to ``_build_level``, recompute the IDENTICAL
        coarse graph and matching -- nothing in the union-find moved -- and
        requeue the identical doomed pairs, forever. A previous version of the
        Loukas schedule did exactly that, and hung under a small ``size_cap``.
        Tracking whether any pair from the current level actually merged, and
        stopping for good the moment a level drains without one, closes that
        loop. Both subclasses carry a test for it.
        """
        size, events = self._size, self._events
        while len(events) < k and not self.exhausted:
            if not self._pending:
                self._build_level()
            progress = False
            while self._pending and len(events) < k:
                u, v = self._pending.pop(0)
                ru, rv = self._find(u), self._find(v)
                if ru == rv or size[ru] + size[rv] > self.size_cap:
                    continue
                self._parent[rv] = ru
                size[ru] += size[rv]
                events.append((ru, rv))
                progress = True
            if not self._pending and not progress:
                self._done = True
        return min(k, len(events))


class LoukasSchedule(_LevelSchedule):
    """Loukas local-variation coarsening, as a bisectable merge stream.

    The published method is multilevel: score candidate contraction sets against
    the preserved subspace, accept greedily, coarsen, RECOMPUTE the subspace on
    the coarse graph, repeat. Edge-based candidate sets make each level a
    matching, so a level supplies at most ``|V|/2`` merges.

    Nestedness survives that structure, which is what lets ``compress`` keep
    bisecting: greedy acceptance within a level is a prefix of that level's
    accepted matching, and levels compose by construction. Events are emitted in
    acceptance order in ORIGINAL node indices, so the inherited replay produces
    the coarsening at any ``k``.

    Levels are built LAZILY, one at a time, when the current level runs out. A
    budget that only needs a shallow coarsening therefore never pays for the
    eigensolves of levels it will not reach -- which matters, because the
    eigensolve is the expensive part on a large graph.

    Under a tight ``size_cap``, the matching is filtered to pairs the cap
    actually allows (see ``_build_level``), so a level can now legitimately
    accept only a handful of merges out of a much larger candidate matching.
    Each such level, however small its progress, still triggers a fresh
    eigensolve for the next attempt -- correct, but a cost cliff worth
    knowing about before sweeping ``size_cap`` on a large graph.
    """

    def __init__(self, g: Graph, *, k: int = 40, size_cap: int | None = None,
                 quotient: str = "unit", levels: int | None = None,
                 device=None, verbose: bool = False) -> None:
        cap = size_cap if size_cap is not None else g.num_nodes
        super().__init__(g, cap, quotient)
        self.k = k
        self.max_levels = levels
        self.device = device
        #: Print one line per level as it is built. A level on Reddit is an
        #: eigensolve over tens of millions of edges followed by a greedy pass
        #: over all of them, and it takes minutes during which this class is
        #: otherwise completely silent. In a sweep that is indistinguishable
        #: from a hang, and the difference decides whether somebody kills a run
        #: that was working. Off by default so the test suite stays quiet.
        self.verbose = verbose
        self.level_residuals: list[float] = []
        #: Wall-clock seconds and coarse ``(|V|, |E|)`` per level, parallel to
        #: ``level_residuals``. The eigensolve is the dominant cost of this
        #: whole reproduction and it is paid once per matching, deep inside a
        #: budget search -- so it is invisible unless recorded here, and a
        #: sweep that did not record it has to be re-run to answer "what did
        #: the baseline cost?", which is a question the write-up asks.
        self.level_seconds: list[float] = []
        self.level_sizes: list[tuple[int, int]] = []

    def _build_level(self) -> None:
        """Score, accept a matching, and queue its merges. One level."""
        if self._done:
            return
        if self.max_levels is not None and len(self.level_residuals) >= self.max_levels:
            self._done = True
            return

        # `len(self._events)` as the replay depth makes this a no-op re-entry
        # into `_advance` (it asks to advance to exactly where it already is,
        # so that while loop does not execute), not an actual rebuild. That
        # relies on `_build_level` only ever running from inside `_advance`
        # with `_pending` empty, i.e. every earlier level's events already
        # applied -- a future refactor calling this from elsewhere would need
        # to re-establish that invariant.
        assignment = self.assignment(len(self._events))
        n_c = int(assignment.max()) + 1 if self.graph.num_nodes else 0
        # preserved_subspace raises for n < 3: torch.lobpcg needs n >= 3k, and
        # no positive k satisfies that below 3 nodes. A graph that small has
        # nothing left worth coarsening anyway, so stop here rather than let
        # the eigensolve raise mid-level -- which would surface hours into a
        # sweep instead of at this well-understood boundary.
        if n_c < 3:
            self._done = True
            return

        coarse = _coarse_graph(self.graph, assignment, n_c, self.quotient)
        if coarse.num_edges == 0:
            self._done = True
            return

        started = time.perf_counter()
        subspace, residual = preserved_subspace(
            coarse, k=min(self.k, max(1, n_c - 1)), device=self.device)
        self.level_residuals.append(residual)
        self.level_sizes.append((n_c, coarse.num_edges))
        if self.verbose:
            print(f"    loukas level {len(self.level_residuals)}: "
                  f"|V|={n_c} |E|={coarse.num_edges} "
                  f"eigensolve {time.perf_counter() - started:.1f}s "
                  f"residual {residual:.2e}", flush=True)

        cost = local_variation_cost(coarse, subspace)
        order = torch.argsort(cost)
        accepted = self._queue_matching(order, coarse, assignment, n_c)
        self.level_seconds.append(time.perf_counter() - started)
        if self.verbose:
            print(f"    loukas level {len(self.level_residuals)}: "
                  f"accepted {accepted} merges of {coarse.num_edges} candidate "
                  f"edges in {self.level_seconds[-1]:.1f}s total", flush=True)
        if accepted == 0:
            self._done = True

class RandomMatchingSchedule(_LevelSchedule):
    """A uniformly random matching per level: the contraction side's control.

    Not a baseline and not a method -- a CONTROL, and the one this study has
    never had. The deletion side has had a matched-cost random control from the
    start, and it is load-bearing: it is what established that Gumbel top-k
    sampling beats deterministic top-k. Every claim that a merge CRITERION does
    work has so far been made against other criteria and never against no
    criterion at all.

    It keeps the level structure and throws away only the scoring. Each level
    draws a uniformly random order over the coarse graph's edges and accepts a
    greedy matching from it, so cluster sizes grow by doubling exactly as they
    do under local variation, and the size profile is matched BY CONSTRUCTION
    rather than by hope. That is the whole point: a flat random edge order fed
    to :class:`hgc.reduce.ContractionSchedule` is not this control, because
    there a single node can absorb an unbounded number of neighbours in one
    pass and the resulting profile is not the one it would be controlling.
    This project has already invalidated one comparison with a "matched"
    control that carried 47% of the target edge count.

    Reading it: compare at matched achieved resource AND matched
    ``cluster_max``, ``cluster_p99`` and ``cluster_mean``, and check those
    agree with the arm being controlled before reading any accuracy.

    It lives in this module rather than beside the compressor because it shares
    the level machinery above, and because it is not the proposed method. No
    eigensolve is involved, so it is cheap where the Loukas baseline is not.
    """

    def __init__(self, g: Graph, *, generator: torch.Generator | None = None,
                 size_cap: int | None = None, quotient: str = "unit",
                 levels: int | None = None) -> None:
        cap = size_cap if size_cap is not None else g.num_nodes
        super().__init__(g, cap, quotient)
        self.generator = generator
        self.max_levels = levels
        #: Levels actually built, the counterpart of the Loukas schedule's
        #: ``level_residuals`` -- there is no residual to record here, but the
        #: depth is still what bounds the largest cluster at ``2 ** levels``.
        self.levels_built = 0

    def _build_level(self) -> None:
        """Draw one uniformly random matching and queue its merges."""
        if self._done:
            return
        if self.max_levels is not None and self.levels_built >= self.max_levels:
            self._done = True
            return

        assignment = self.assignment(len(self._events))
        n_c = int(assignment.max()) + 1 if self.graph.num_nodes else 0
        # Two nodes is the smallest graph with a merge in it. The Loukas
        # schedule stops at three instead, but only because ``torch.lobpcg``
        # needs ``n >= 3k``; nothing here solves an eigenproblem.
        if n_c < 2:
            self._done = True
            return

        coarse = _coarse_graph(self.graph, assignment, n_c, self.quotient)
        if coarse.num_edges == 0:
            self._done = True
            return
        self.levels_built += 1

        # The only line that differs from local variation: a uniform
        # permutation where that scores. Everything below is the same greedy
        # matching over the same coarse edges under the same cap, which is what
        # makes this a control on the criterion alone.
        order = torch.randperm(coarse.num_edges, generator=self.generator)
        if self._queue_matching(order, coarse, assignment, n_c) == 0:
            self._done = True

def heavy_edge_proximity(g: Graph) -> Tensor:
    """Heavy-edge matching's score, ``w_e / max(wmax_u, wmax_v)``.

    ``wmax_v`` is the heaviest edge incident to ``v``, plus the reference's
    ``1e-5`` guard (graph-coarsening ``get_proximity_measure``, "heavy_edge"),
    kept so the scores agree with it exactly. Larger is merged first: an edge
    that is the heaviest at both of its endpoints scores one.

    On an unweighted graph every score is identical, so a first level is
    decided by tie-breaking alone; the method only starts to discriminate once
    merged edges carry summed weight. That is the published method's property,
    and the reason this arm must be read beside the random-matching control.
    """
    w = _edge_weights(g)
    if g.num_edges == 0:
        return w
    row, col = g.edge_index
    wmax = torch.zeros(g.num_nodes, dtype=torch.float64)
    wmax.scatter_reduce_(0, row, w, reduce="amax")
    wmax.scatter_reduce_(0, col, w, reduce="amax")
    wmax += 1e-5
    return w / torch.maximum(wmax[row], wmax[col])


def algebraic_distance(g: Graph, *, vectors: int = 10, iterations: int = 20,
                       generator: torch.Generator | None = None,
                       init: Tensor | None = None,
                       floor: float | None = None, device=None) -> Tensor:
    """Per-edge algebraic distance, ``max_k (x_k(u) - x_k(v))^2``.

    The test vectors are the reference's (graph-coarsening
    ``generate_test_vectors``, method "JC"): Gaussian, scaled by ``1/sqrt(N)``,
    then relaxed by ``iterations`` damped Jacobi sweeps
    ``x <- x/2 + (D^-1 W x)/2`` for the weighted adjacency ``W`` without its
    diagonal. Nodes that relax to the same value are algebraically close
    (Chen and Safro, 2011), so SMALLER is merged first.

    The reference scores ``min_k 1 / max((x_k(u) - x_k(v))^2, 1e-6)``, which
    orders edges exactly as this does except that every gap under ``1e-6``
    ties. That floor is scale-dependent -- the vectors start at ``1/sqrt(N)``,
    so on a large graph the relaxed gaps sit far below it -- and it is off by
    default; ``floor=1e-6`` reproduces it. See the module docstring.

    Float64 throughout, and the per-edge gathers are blocked: ``x[row]`` is an
    ``|E| x vectors`` allocation, the documented trap.
    """
    n = g.num_nodes
    dev = torch.device("cpu") if device is None else torch.device(device)
    w = _edge_weights(g).to(dev)
    if g.num_edges == 0:
        return w
    edge_index = g.edge_index.to(dev)
    row, col = edge_index[0], edge_index[1]
    if init is None:
        x = torch.randn(n, vectors, generator=generator, dtype=torch.float64)
        x = (x / n ** 0.5).to(dev)
    else:
        x = init.to(device=dev, dtype=torch.float64).clone()
    deg = torch.zeros(n, dtype=torch.float64, device=dev)
    deg.index_add_(0, row, w).index_add_(0, col, w)
    inv = torch.where(deg > 0, 1.0 / deg.clamp_min(1e-300), torch.zeros_like(deg))

    k = int(x.size(1))
    blocks = edge_blocks(g.num_edges, k, _F64_BLOCK_ELEMS)
    for _ in range(iterations):
        wx = torch.zeros_like(x)
        for lo in blocks:
            hi = lo + blocks.step
            r, c, wb = row[lo:hi], col[lo:hi], w[lo:hi].unsqueeze(1)
            wx.index_add_(0, r, wb * x[c])
            wx.index_add_(0, c, wb * x[r])
        x = 0.5 * x + 0.5 * inv.unsqueeze(1) * wx

    dist = torch.empty(g.num_edges, dtype=torch.float64, device=dev)
    for lo in blocks:
        hi = lo + blocks.step
        dist[lo:hi] = ((x[row[lo:hi]] - x[col[lo:hi]]) ** 2).max(1).values
    if floor is not None:
        dist = dist.clamp_min(floor)
    return dist.cpu()


def _descending_with_random_ties(key: Tensor,
                                 generator: torch.Generator | None) -> Tensor:
    """Edge order by descending ``key``, ties broken uniformly at random.

    A stable sort over a random permutation: equal keys keep the permutation's
    order. The reference breaks ties with numpy's unstable ``argsort``, i.e.
    arbitrarily and in a way that depends on the edge list's layout; a seeded
    uniform tie-break is the reproducible version of "arbitrary", and it does
    not favour low node indices the way a stable sort of the raw edge list
    would.
    """
    perm = torch.randperm(key.numel(), generator=generator)
    idx = torch.sort(-key[perm], stable=True).indices
    return perm[idx]


class _ProximitySchedule(_LevelSchedule):
    """A level-structured matching ordered by a per-edge proximity.

    Loukas's reference ``coarsen`` for its non-variational methods: score every
    edge of the current coarse graph, accept a greedy matching largest score
    first, contract, rescore. A subclass supplies :meth:`_proximity` only.

    Each level is scored on ``Pi^T W Pi`` with the diagonal dropped -- summed
    inter-cluster weights, no self-loops -- which is what the reference builds
    between levels (``zero_diag(coarsen_matrix(W, C))``). That is independent of
    the quotient the TRAINING graph uses, which ``quotient`` still sets through
    the inherited replay.
    """

    def __init__(self, g: Graph, *, generator: torch.Generator | None = None,
                 size_cap: int | None = None, quotient: str = "unit",
                 levels: int | None = None) -> None:
        cap = size_cap if size_cap is not None else g.num_nodes
        super().__init__(g, cap, quotient)
        self.generator = generator
        self.max_levels = levels
        #: Levels actually built; the depth bounds the largest cluster at
        #: ``2 ** levels``, as for the random-matching control.
        self.levels_built = 0
        self.level_seconds: list[float] = []

    def _proximity(self, coarse: Graph) -> Tensor:
        """Per-edge score on ``coarse``; larger is merged first."""
        raise NotImplementedError

    def _build_level(self) -> None:
        if self._done:
            return
        if self.max_levels is not None and self.levels_built >= self.max_levels:
            self._done = True
            return

        assignment = self.assignment(len(self._events))
        n_c = int(assignment.max()) + 1 if self.graph.num_nodes else 0
        if n_c < 2:
            self._done = True
            return
        coarse = _coarse_graph(self.graph, assignment, n_c, "unit")
        if coarse.num_edges == 0:
            self._done = True
            return
        self.levels_built += 1

        started = time.perf_counter()
        order = _descending_with_random_ties(self._proximity(coarse), self.generator)
        accepted = self._queue_matching(order, coarse, assignment, n_c)
        self.level_seconds.append(time.perf_counter() - started)
        if accepted == 0:
            self._done = True


class HeavyEdgeSchedule(_ProximitySchedule):
    """Heavy-edge matching, the multigrid heuristic in Loukas's library.

    One of the coarseners behind the coarsening-for-GNN table of Huang et al.
    (KDD 2021), reproduced from graph-coarsening commit 1d7aad0. Uncapped by
    default, like the published method; see :func:`heavy_edge_proximity` for
    why its first level on an unweighted graph is a random matching.
    """

    def _proximity(self, coarse: Graph) -> Tensor:
        return heavy_edge_proximity(coarse)


class AlgebraicJCSchedule(_ProximitySchedule):
    """Algebraic-distance matching with Jacobi-relaxed test vectors.

    The "algebraic_JC" method of Loukas's library, as used by Huang et al.
    (KDD 2021), reproduced from graph-coarsening commit 1d7aad0: ten Gaussian
    test vectors, twenty damped Jacobi sweeps, fresh vectors at every level.
    The vectors are drawn from ``generator``, so a seeded schedule is
    reproducible where the reference's unseeded ``np.random`` is not.
    """

    def __init__(self, g: Graph, *, vectors: int = 10, iterations: int = 20,
                 floor: float | None = None, device=None, **kwargs) -> None:
        super().__init__(g, **kwargs)
        self.vectors = vectors
        self.iterations = iterations
        self.floor = floor
        self.device = device

    def _proximity(self, coarse: Graph) -> Tensor:
        return -algebraic_distance(coarse, vectors=self.vectors,
                                   iterations=self.iterations,
                                   generator=self.generator, floor=self.floor,
                                   device=self.device)


def _coarse_graph(g: Graph, assignment: Tensor, n_c: int, quotient: str) -> Graph:
    """The coarse graph at a given assignment, for the next level to score.

    Features are combined with ``index_add_``, i.e. a SUM of member features
    rather than a mean. That is harmless here: nothing in the level loop reads
    the feature values, only their dtype and device (``preserved_subspace``
    builds its normalised-adjacency matrix from ``g.x.device``/``g.x.dtype``
    alone). A reader expecting the usual restriction operator should not infer
    one is being applied here -- this is bookkeeping for the eigensolve's
    scratch tensor, not the mean-restriction used by ``reduction()``.
    """
    from .reduce import _coarsen_edges

    mass = quotient == "mass"
    out = _coarsen_edges(g, assignment, n_c, keep_mass=mass)
    x_c = torch.zeros(n_c, g.dim, dtype=g.x.dtype).index_add_(0, assignment, g.x)
    return Graph(out[0], x_c, n_c, out[1], out[2] if mass else None)
