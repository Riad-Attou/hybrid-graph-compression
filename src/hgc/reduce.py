"""Edge deletion and node contraction under a shared budget.

The scoring heuristics here are the starting point for the algorithm bake-off,
not the thesis's proposed method. Two findings from the interactive sandbox are
already baked in and should be re-established on real graphs before being
claimed:

*   Deterministic top-k deletion by redundancy is BEATEN by a matched-cost
    random control. Taking every triangle-rich edge at once hollows dense
    clusters out and fragments the graph. Sampling weighted by the same score
    thins them evenly and beats both. Hence :func:`sparsify` samples.
*   Redundancy must not be inflated for low-degree edges. A bridge has no
    neighbourhood overlap and must be deleted last, never first.

The budget accounting in :func:`compress` is CLOSED-LOOP, and that is not a
detail. Contraction does not only remove nodes: it also drops intra-cluster
edges and collapses parallel superedges into one weighted edge. Pricing a merge
at its node cost alone understates what it saves by a factor of two on a real
citation graph, so an open-loop schedule hands the coarsening arm roughly twice
the compute of the deletion arm it is supposedly matched against. That is
precisely the uncontrolled comparison this thesis exists to remove, so the
solver measures the achieved cost and searches, rather than predicting it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .propagate import Graph, degrees

__all__ = [
    "Reduction",
    "ContractionSchedule",
    "SparsifyResult",
    "DELETION_SCORES",
    "KEEP_WEIGHTED",
    "certificate_weights",
    "inclusion_probabilities",
    "matching_order",
    "contraction_schedule",
    "contract",
    "sparsify",
    "compress",
    "edgeless",
    "degree_preserving_weights",
    "impurity_increase",
]


#: Depth-weight schemes for the multi-depth certificate. See
#: :func:`certificate_weights`.
WARD_WEIGHTS = ("tight", "loose")


def certificate_weights(norms, scheme: str = "tight") -> list[float]:
    """Depth weights ``eta_t`` for the stacked Ward signal.

    ``norms[k-1]`` is ``||S^k X||_F^2`` for ``k = 1..K``; the return value is
    indexed by depth ``t = 0..K`` and multiplies ``delta_t^2 = ||(I-Q) S^t X||_F^2``
    in a bound on ``L_prop = sum_k ||S^k X - S_hat^k X||^2 / ||S^k X||^2``. With
    ``c_k = 1/||S^k X||^2`` the two schemes come from two bounds on the same
    quantity.

    ``tight`` (default)
        From the recursion. Write ``E_k = S^k X - S_hat^k X`` and
        ``r_k = Q S^k X - S_hat^k X``. Orthogonality gives
        ``||E_k||^2 = delta_k^2 + ||r_k||^2`` exactly. For ``k >= 2``,
        ``S_hat^{k-1} X`` already lies in the range of ``Q``, so
        ``S_hat^k X = Q S S_hat^{k-1} X`` and therefore ``r_k = Q S E_{k-1}``;
        since ``||Q S||_2 <= 1`` this gives ``||r_k|| <= ||E_{k-1}||`` and hence

            ``||E_k||^2 <= delta_k^2 + ||E_{k-1}||^2 <= sum_{t<=k} delta_t^2``

        (the ``t = 0`` term enters through ``r_1 = Q S (I - Q) X``, which is
        bounded by ``delta_0``, because ``S_hat X = Q S Q X`` does not simplify
        the way the later powers do). Collecting coefficients,
        ``eta_t = sum_{k >= max(t,1)} c_k``.

    ``loose``
        The bound ``||E_k||^2 <= delta_k^2 + k sum_{t<k} delta_t^2``, obtained
        from the telescoping ``r_k = sum_{t<k} S_hat^{k-1-t} Q S (I-Q) S^t X``
        followed by Cauchy-Schwarz. It is VALID -- every run recorded under it
        minimises a genuine upper bound -- but it is loose by the factor ``k``
        on every earlier depth, and the weights it induces under-weight the
        deepest snapshot by roughly a factor of two in amplitude. Kept as a
        named arm so recorded runs remain reproducible.

    An external review proposed a third form, ``||E_k||^2 <= delta_k^2 +
    delta_{k-1}^2``, which drops every earlier depth. It is FALSE: its
    derivation drops the ``Q S r_{k-1}`` term of the recursion above, and
    choosing ``X = S^{-1} Y`` with ``Y`` in the range of ``Q`` forces
    ``delta_1 = 0`` while leaving ``r_2 = (Q S)^2 (I - Q) X`` non-zero. Do not
    reinstate it; ``tests/test_invariants.py`` carries that counterexample.
    """
    if scheme not in WARD_WEIGHTS:
        raise ValueError(f"scheme must be one of {WARD_WEIGHTS}, got {scheme!r}")
    c = [1.0 / max(float(v), 1e-30) for v in norms]
    depth = len(c)
    if scheme == "tight":
        # eta_t = sum_{k >= max(t,1)} c_k; t = 0 and t = 1 coincide
        return [sum(c[max(t, 1) - 1:]) for t in range(depth + 1)]
    eta = [sum((k + 1) * c[k] for k in range(depth))]
    for t in range(1, depth + 1):
        eta.append(c[t - 1] + sum((k + 1) * c[k] for k in range(t, depth)))
    return eta


@dataclass(frozen=True)
class Reduction:
    """A compressed graph together with the mapping back to the original."""

    graph: Graph
    assignment: Tensor  # [n_original], supernode id per original node
    n_original: int
    m_original: int
    num_contractions: int
    num_deletions: int
    #: Whether the requested budget was actually attainable. False means the
    #: target sits below this graph's sparsification floor: every edge was
    #: deleted and the node term still exceeds it. The budget is then below the
    #: minimum reachable budget, which is a result, not an error: callers must
    #: report it rather than treat the run as matched.
    reached: bool = True
    #: Diagnostics from degree-preserving reweighting, when it was applied.
    #: ``isolated`` counts nodes whose degree no weighting can restore, so a
    #: large value means the surviving support cannot carry the original degree
    #: sequence at all and the reweighting is a partial repair, not a fix.
    reweight: dict[str, float] | None = None
    #: Diagnostics from the deletion strategy's scorer -- see
    #: :class:`SparsifyResult`. Empty when the strategy had nothing to report
    #: or when no deletion happened at all.
    deletion_report: dict[str, float] | None = None

    @property
    def members(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in range(self.graph.num_nodes)]
        for i, c in enumerate(self.assignment.tolist()):
            out[c].append(i)
        return out


# ── node contraction ────────────────────────────────────────────────────────


def matching_order(g: Graph, *, generator: torch.Generator | None = None,
                   strategy: str = "feature", cost_fn=None,
                   score_device=None, signal: Tensor | None = None,
                   posterior: Tensor | None = None,
                   impurity_weight: float = 0.0) -> Tensor:
    """The order in which edges are offered to the matching.

    Kept separate from :func:`contract` because the budget solver probes the
    same matching at many merge counts and every probe must see the SAME order.
    Drawing a fresh permutation per call, as the random control would, makes
    the achieved saving non-monotone in the merge count and the search
    converges to nothing.

    Strategies:

    ``feature``
        Closest raw feature distance first. The original heuristic, kept as a
        baseline. On ogbn-arxiv it is BEATEN by ``random``, which is what
        motivated ``cost``.
    ``random``
        Uniform. The matched-cost control, and a strong one: sampling edges
        uniformly on a heavy-tailed graph lands on hub endpoints far more often
        than feature similarity does, and hub merges collapse many parallel
        superedges at once.
    ``cost``
        Cost saved per unit of fidelity lost, sampled by Gumbel top-k. Damage is
        the depth-0 projection residual, which is myopic: the objective is
        multi-depth.
    ``ward``
        As ``cost``, but damage is the weighted-Ward increment of a certified
        upper bound on the MULTI-DEPTH loss. Requires ``signal``.

        Exact for a merge of two SINGLETONS, and only then. The order is scored
        once on the original graph and never rescored, because the budget
        solver probes the same matching at many merge counts and every probe
        must see the same order (see the note above). Once ``u`` and ``v`` have
        merged, the true increment of joining that cluster to a third node uses
        the cluster's mass and centroid, not the endpoint's. Say "the Ward
        increment of the pair" rather than "the exact Ward increment of the
        merge" anywhere this is described.

    Any of the scored strategies may additionally be made PURITY-AWARE by
    supplying ``posterior`` and a positive ``impurity_weight``. Propagation
    fidelity is blind to the fact that merging ties predictions together, and on
    an easy task that is what decides the comparison, so the damage term gains
    the exact ceiling loss of the merge.
    """
    if g.num_edges == 0:
        return torch.zeros(0, dtype=torch.int64)
    if strategy == "random":
        return torch.randperm(g.num_edges, generator=generator)
    if strategy == "feature":
        return torch.argsort(_edge_sqdist(g.x, g.edge_index))
    if strategy not in ("cost", "ward"):
        raise ValueError(f"unknown matching strategy: {strategy!r}")
    if cost_fn is None:
        raise ValueError(f"the {strategy!r} matching strategy needs cost_fn")
    if strategy == "ward" and signal is None:
        raise ValueError("the 'ward' matching strategy needs signal")

    score = _merge_score(g, cost_fn, device=score_device,
                         signal=g.x if strategy == "cost" else signal,
                         posterior=posterior, impurity_weight=impurity_weight)
    gumbel = -torch.log(
        -torch.log(torch.rand(g.num_edges, generator=generator,
                              dtype=torch.float64) + 1e-12) + 1e-12
    )
    return torch.argsort(score.log() + gumbel, descending=True)


def _merge_score(g: Graph, cost_fn, device=None, signal: Tensor | None = None,
                 posterior: Tensor | None = None,
                 impurity_weight: float = 0.0) -> Tensor:
    """Cost saved by merging an edge's endpoints, over the fidelity it costs.

    The feature-only heuristic prices every merge as if each saved the same
    amount. It does not. Under a cost budget the two halves are:

    *saving* --- a merge removes one node, the edge itself, and one edge for
    every common neighbour, since those become parallel superedges and
    collapse. On a heavy-tailed graph that term varies by orders of magnitude
    across edges, and ignoring it is why feature matching needs 45% more merges
    than random to reach the same budget.

    *damage* --- under the degree-consistent pair, merging ``u`` and ``v``
    replaces their signals with the projection onto the in-cluster
    ``sqrt(deg)`` direction, and the residual is exactly

    .. math::
        \\frac{d_u d_v}{d_u + d_v}
        \\left\\| \\frac{x_u}{\\sqrt{d_u}} - \\frac{x_v}{\\sqrt{d_v}} \\right\\|^2

    Note the features are degree-normalised. The feature heuristic compares raw
    ``x_u`` against ``x_v``, which is inconsistent with the lifting operator it
    is judged by.

    ``signal`` selects what damage is measured on. With the raw features it is
    the depth-0 residual. With the stacked, weighted propagated snapshots
    (:func:`certificate_weights`) it becomes the Ward increment of a certified
    bound on the multi-depth loss -- the quantity actually being optimised,
    rather than a proxy for it.

    That increment is EXACT for a pair of singletons and approximate after
    that: scores are computed once, on the original graph, so a merge offered
    later is still priced by its endpoints' degrees and embeddings rather than
    by the masses and centroids of the clusters those endpoints now belong to.
    The fixed order is deliberate -- see :func:`matching_order` -- so this is a
    known approximation, not an oversight, and it must be described as one.
    """
    from .propagate import degrees

    d = g.dim
    row, col = g.edge_index
    feats = g.x if signal is None else signal
    common, _ = _common_neighbours(g, device=device)

    # affine in |V| and |E|, so a unit difference recovers each coefficient
    base = cost_fn(0, 0, d)
    per_node = cost_fn(1, 0, d) - base
    per_edge = cost_fn(0, 1, d) - base
    saving = per_node + per_edge * (1.0 + common.double())

    deg = degrees(g).double()
    du, dv = deg[row], deg[col]
    xn = feats.double() / deg.sqrt().unsqueeze(1)
    damage = (du * dv / (du + dv)) * _edge_sqdist(xn, g.edge_index)

    if impurity_weight and posterior is not None:
        # Scaled by the median propagation damage so the multiplier is
        # dimensionless: weight 1 means a fully cross-label merge costs about as
        # much as a typical merge already costs in fidelity.
        scale = float(damage.median()).__abs__() or 1.0
        damage = damage + impurity_weight * scale * impurity_increase(
            posterior.to(damage.device), g.edge_index).double()

    return saving / (damage + 1e-12)


def impurity_increase(posterior: Tensor, edge_index: Tensor) -> Tensor:
    """Exact loss of achievable accuracy from merging each edge's endpoints.

    A merged cluster carries ONE prediction for all its members, so its best
    possible contribution is its largest class mass. Merging clusters with class
    masses ``a`` and ``b`` therefore costs

        max_l a_l + max_l b_l - max_l (a_l + b_l)   >= 0

    exactly, and this is the quantity that decides the family comparison on an
    easy task: on Reddit at budget 0.30 pure contraction's ceiling falls below
    what pure deletion actually achieves, so no propagation-fidelity argument
    can rescue it.

    ``posterior`` is one row per node. Observed training labels are one-hot;
    every other node carries a teacher's calibrated probabilities. Held-out
    labels are never read -- the ceiling computed FROM test labels is analysis
    only and must not steer the algorithm.

    Computed in blocks. Gathering one posterior row per edge materialises an
    ``[|E|, classes]`` tensor, which on Reddit is 57.3 million edges by 41
    classes -- 9.4 GB, and the sum needs a second copy. Blocking is exact; only
    the peak allocation changes.
    """
    from .metrics import edge_blocks

    row, col = edge_index
    m, k = int(row.numel()), int(posterior.size(1))
    out = torch.empty(m, dtype=posterior.dtype, device=posterior.device)
    blocks = edge_blocks(m, k)
    step = blocks.step
    for lo in blocks:
        a = posterior[row[lo:lo + step]]
        b = posterior[col[lo:lo + step]]
        out[lo:lo + step] = (a.max(1).values + b.max(1).values
                             - (a + b).max(1).values).clamp_min(0)
    return out.clamp_min(0)


def _edge_sqdist(x: Tensor, edge_index: Tensor) -> Tensor:
    """``||x_u - x_v||^2`` per edge, in blocks.

    Written the obvious way this gathers an ``[|E|, d]`` tensor, which is 29 GB
    on Reddit at width 128 for a result that is one number per edge. Blocking
    is exact; only the peak allocation changes.
    """
    from .metrics import edge_blocks

    row, col = edge_index
    m, d = int(row.numel()), int(x.size(1))
    out = torch.empty(m, dtype=x.dtype, device=x.device)
    blocks = edge_blocks(m, d)
    step = blocks.step
    for lo in blocks:
        r, c = row[lo:lo + step], col[lo:lo + step]
        out[lo:lo + step] = ((x[r] - x[c]) ** 2).sum(1)
    return out


class _ReplaySchedule:
    """Merge events replayed into a nested family of coarsenings.

    ``compress`` depends on exactly four members of a schedule -- ``graph``,
    ``exhausted``, ``counts`` and ``reduction`` -- and this class supplies all
    of them from a list of ``(survivor, absorbed)`` events in ORIGINAL node
    indices. Subclasses decide only where those events come from: a fixed
    matching order for :class:`ContractionSchedule`, repeated eigensolves for
    the Loukas baseline.

    Nestedness is the contract: applying the first ``k`` events must always be
    a refinement of applying the first ``k+1``, because every acceptance test
    depends only on merges already made. So node and edge counts are monotone
    in ``k``, which is what lets :func:`compress` bisect for the merge count
    that hits a cost target. It is asserted per implementation in the test
    suite via ``tests/schedule_contract.py``.

    The union-find pass runs lazily and only once; probes are answered by
    replaying the recorded merge events, which is cheap. One schedule is
    intended to be reused across every budget and mix of a given seed.
    """

    def __init__(self, g: Graph, size_cap: int, quotient: str = "unit") -> None:
        if quotient not in ("unit", "mass"):
            raise ValueError(f"quotient must be 'unit' or 'mass', got {quotient!r}")
        self.graph = g
        self.quotient = quotient
        self.size_cap = size_cap
        self._parent = list(range(g.num_nodes))
        self._size = [1] * g.num_nodes
        self._events: list[tuple[int, int]] = []   # (survivor, absorbed) roots
        self._counts: dict[int, tuple[int, int]] = {}

    def _find(self, a: int) -> int:
        parent = self._parent
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _advance(self, k: int) -> int:
        """Extend the merge list toward ``k`` events. Returns what was reached."""
        raise NotImplementedError

    @property
    def exhausted(self) -> bool:
        """True once the source of events is blocked or spent."""
        raise NotImplementedError

    def assignment(self, k: int) -> Tensor:
        """Supernode id per original node after the first ``k`` merges.

        Replayed from scratch rather than undone: each recorded survivor was a
        root when its event was accepted, so applying the first ``k`` events to
        a fresh parent array reproduces that prefix exactly.
        """
        k = self._advance(max(0, k))
        n = self.graph.num_nodes
        parent = torch.arange(n, dtype=torch.int64)
        if k:
            ev = self._events[:k]
            parent[torch.tensor([b for _, b in ev])] = torch.tensor(
                [a for a, _ in ev], dtype=torch.int64
            )
            while True:                      # pointer jumping; halves depth each pass
                nxt = parent[parent]
                if torch.equal(nxt, parent):
                    break
                parent = nxt
        # contiguous relabelling; the labels themselves carry no meaning
        _, assignment = torch.unique(parent, return_inverse=True)
        return assignment

    def counts(self, k: int) -> tuple[int, int]:
        """``(|V|, |E|)`` after the first ``k`` merges. Memoised."""
        k = self._advance(max(0, k))
        if k not in self._counts:
            assignment = self.assignment(k)
            n_c = int(assignment.max()) + 1 if self.graph.num_nodes else 0
            edge_index_c, *_ = _coarsen_edges(self.graph, assignment, n_c)
            self._counts[k] = (n_c, int(edge_index_c.size(1)))
        return self._counts[k]

    def reduction(self, k: int) -> Reduction:
        """Materialise the coarsening at ``k`` merges, features included.

        Restriction ``R`` averages member features, so ``X_c = R X``.
        Intra-cluster edges are dropped and parallel superedges are summed into
        a weight; that convention is deliberate and must be ablated, not
        assumed (see the reduction-matrix taxonomy cited in the thesis).
        """
        g = self.graph
        k = self._advance(max(0, k))
        assignment = self.assignment(k)
        n_c = int(assignment.max()) + 1 if g.num_nodes else 0

        # X_c = R X, with R averaging
        members = torch.zeros(n_c, dtype=g.x.dtype).index_add_(
            0, assignment, torch.ones(g.num_nodes, dtype=g.x.dtype)
        )
        x_c = torch.zeros(n_c, g.dim, dtype=g.x.dtype).index_add_(0, assignment, g.x)
        x_c = x_c / members.unsqueeze(1)

        mass = self.quotient == "mass"
        coarse = _coarsen_edges(g, assignment, n_c, keep_mass=mass)
        edge_index_c, weight_c = coarse[0], coarse[1]
        loop_c = coarse[2] if mass else None
        self._counts[k] = (n_c, int(edge_index_c.size(1)))

        return Reduction(
            graph=Graph(edge_index_c, x_c, n_c, weight_c, loop_c),
            assignment=assignment,
            n_original=g.num_nodes,
            m_original=g.num_edges,
            num_contractions=k,
            num_deletions=0,
        )


class ContractionSchedule(_ReplaySchedule):
    """The nested family of coarsenings produced by one matching order.

    Merges accepted under a fixed order are nested: the matching at ``k+1``
    accepts exactly the merges of the matching at ``k`` plus one more, because
    every acceptance test depends only on merges already made.
    """

    #: Edges pulled into Python one block at a time. The union-find has to be a
    #: Python loop, but materialising the whole visitation order as Python ints
    #: costs about 100 bytes an edge -- fine at a million edges, several
    #: gigabytes at Reddit's fifty-seven million. Buffering keeps the loop at
    #: list speed with bounded memory.
    _BLOCK = 1 << 20

    def __init__(self, g: Graph, order: Tensor, size_cap: int,
                 quotient: str = "unit") -> None:
        super().__init__(g, size_cap, quotient)
        self._order = order
        self._n_order = int(order.numel())
        self._cursor = 0                      # position reached in the order
        self._blk_lo = self._blk_hi = 0
        self._blk_u: list[int] = []
        self._blk_v: list[int] = []

    def _load_block(self, at: int) -> None:
        lo = at
        hi = min(lo + self._BLOCK, self._n_order)
        idx = self._order[lo:hi]
        self._blk_u = self.graph.edge_index[0][idx].tolist()
        self._blk_v = self.graph.edge_index[1][idx].tolist()
        self._blk_lo, self._blk_hi = lo, hi

    def _advance(self, k: int) -> int:
        """Extend the merge list toward ``k`` events. Returns what was reached."""
        cap, size, events = self.size_cap, self._size, self._events
        while len(events) < k and self._cursor < self._n_order:
            if not (self._blk_lo <= self._cursor < self._blk_hi):
                self._load_block(self._cursor)
            j = self._cursor - self._blk_lo
            self._cursor += 1
            ru, rv = self._find(self._blk_u[j]), self._find(self._blk_v[j])
            if ru == rv or size[ru] + size[rv] > cap:
                continue
            self._parent[rv] = ru
            size[ru] += size[rv]
            events.append((ru, rv))
        return min(k, len(events))

    @property
    def exhausted(self) -> bool:
        """True once the size cap has blocked every remaining edge."""
        return self._cursor >= self._n_order


def _arms(random_order: bool, matching: str | None,
          deletion: str | None) -> tuple[str, str]:
    """Resolve the two operation strategies.

    ``random_order`` randomises BOTH families at once. That is a convenience,
    and it was also a trap: a single flag made the random control ambiguous at
    intermediate mixes, where it was silently controlling two things. Prefer
    naming the arms.
    """
    default_m, default_d = ("random", "random") if random_order else ("feature", "redundancy")
    return matching or default_m, deletion or default_d


def default_size_cap() -> int:
    """The cluster-size cap applied when a caller names none. It is 4.

    **The untuned cap ``max(2, |V| // 12)`` costs up to ten accuracy points.**
    Removing the cap entirely is a one-directional test and cannot show that
    value to be about right; probed in the other direction it is not. Both
    datasets are trained at both caps, and both say 4:

    * **Reddit**, memory budget, seven budgets, ten paired seeds: cap 4 beats
      ``|V|/12`` by +0.08, +0.80, +3.02, +4.80, +6.83, +9.86 and **+10.07**
      points from budget 0.90 down to 0.51, with cap 64 between them at all
      three control budgets -- monotone, no interior optimum;
    * **ogbn-arxiv**, runtime budget at the measured price, ten paired seeds:
      cap 4 beats it by **+0.97** at budget 0.80 (t = 9.97) and **+1.86** at
      0.76 (t = 22.35).

    **The ceilings disagree with each other and the accuracies do not, which is
    the part worth remembering.** On Reddit a tight cap raises ``ceiling_train``
    by 10.3 points; on ogbn-arxiv it LOWERS it by 1.2 to 1.4, and cap 4 still
    wins on accuracy there. The reason is that ogbn-arxiv is fidelity-limited in
    every fitted cell while Reddit is ceiling-limited in most, so on ogbn-arxiv
    the ceiling is not the binding branch and a ceiling probe cannot decide this
    question at all. What decides it there is edges: at budget 0.80 cap 4
    retains 938 367 against 675 589, and the fitted fidelity branch's 3.2 points
    per halving of edges predicts +1.52 and +2.03 against the measured +0.97 and
    +1.86.

    4 is the tightest cap that still reaches the budget BY CONTRACTING on
    Reddit: cap 2 makes the matching exhaust, closing its residual by deletion,
    which is a different operation and must never be tabulated as pure
    contraction. So this is "the tightest cap that still contracts", measured on
    two datasets and two budgets -- **not a tuned value**, and it must never be
    described as one.

    **Two hazards this creates.**

    *   A row whose ``size_cap`` field is ``None`` and which carries no
        ``size_cap_effective`` ran under ``max(2, |V| // 12)``, not under 4 --
        that is about 805 recorded runs. Rows that carry ``size_cap_effective``
        record the cap actually used, and it is the field to read.
    *   A new sweep that does not pass ``--size-cap`` no longer pairs with the
        recorded corpus, which was built at the old default. Pass it explicitly
        when extending an existing table.
    """
    return 4


def contraction_schedule(g: Graph, *, generator: torch.Generator | None = None,
                         random_order: bool = False, matching: str | None = None,
                         cost_fn=None, score_device=None, quotient: str = "unit",
                         signal: Tensor | None = None,
                         posterior: Tensor | None = None,
                         impurity_weight: float = 0.0,
                         size_cap: int | None = None) -> ContractionSchedule:
    """Build a reusable schedule for one matching order."""
    cap = size_cap if size_cap is not None else default_size_cap()
    strategy, _ = _arms(random_order, matching, None)
    return ContractionSchedule(
        g,
        matching_order(g, generator=generator, strategy=strategy, cost_fn=cost_fn,
                       score_device=score_device, signal=signal,
                       posterior=posterior, impurity_weight=impurity_weight),
        cap, quotient,
    )


def contract(g: Graph, num_merges: int, *, generator: torch.Generator | None = None,
             random_order: bool = False, matching: str | None = None,
             cost_fn=None, score_device=None, quotient: str = "unit",
             size_cap: int | None = None) -> Reduction:
    """Merge adjacent pairs under a cluster-size cap, in matching order.

    A thin front end over :class:`ContractionSchedule`, so there is exactly one
    implementation of the coarsening algebra for the invariants to guard.
    """
    schedule = contraction_schedule(
        g, generator=generator, random_order=random_order, matching=matching,
        cost_fn=cost_fn, score_device=score_device, quotient=quotient,
        size_cap=size_cap,
    )
    return schedule.reduction(max(0, min(num_merges, g.num_nodes - 1)))


def _coarsen_edges(g: Graph, assignment: Tensor, n_c: int,
                   *, keep_mass: bool = False):
    """``A_c = Pi^T A Pi``, returned row < col.

    ``keep_mass=False`` DISCARDS the diagonal: intra-cluster edges vanish and
    every supernode later receives a unit self-loop. That is the operation the
    thesis originally defined, and it is lossy -- the coarse operator is then
    not the Galerkin projection of the original, and the defect is large
    (spectral norm 0.75 on a graph whose operator norm is 1).

    ``keep_mass=True`` retains the diagonal as a weighted self-loop carrying
    ``|c| + 2 * (intra-cluster edge weight)``, i.e. the full ``Pi^T (A+I) Pi``.
    Its row sums are then exactly the original cluster degree masses, and the
    resulting operator satisfies ``S_c = P^T S P`` exactly. Both are kept: they
    are DIFFERENT admissible operations, not two spellings of one.
    """
    device, dtype = g.x.device, g.x.dtype
    sizes = torch.bincount(assignment, minlength=n_c).to(dtype)
    if g.num_edges == 0:
        empty = (torch.zeros(2, 0, dtype=torch.int64, device=device),
                 torch.zeros(0, dtype=dtype, device=device))
        return (*empty, sizes) if keep_mass else empty

    a = assignment[g.edge_index[0]]
    b = assignment[g.edge_index[1]]
    keep = a != b  # intra-cluster edges leave the off-diagonal
    if keep_mass:
        w_all = (torch.ones(g.num_edges, dtype=dtype, device=device)
                 if g.edge_weight is None else g.edge_weight)
        loop = (g.self_loop.clone() if g.self_loop is not None else sizes.new_zeros(n_c))
        if g.self_loop is None:
            loop = sizes.clone()
        else:
            loop = torch.zeros(n_c, dtype=dtype, device=device).index_add_(
                0, assignment, g.self_loop.to(dtype))
        # each undirected intra-cluster edge appears twice in Pi^T A Pi
        loop = loop.index_add_(0, a[~keep], 2.0 * w_all[~keep])
    a, b = a[keep], b[keep]
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)

    w = (
        torch.ones(g.num_edges, dtype=g.x.dtype)
        if g.edge_weight is None
        else g.edge_weight
    )[keep]

    key = lo * n_c + hi
    uniq, inverse = torch.unique(key, return_inverse=True)
    weight = torch.zeros(uniq.numel(), dtype=g.x.dtype,
                         device=g.x.device).index_add_(0, inverse, w)
    out = (torch.stack([uniq // n_c, uniq % n_c]), weight)
    return (*out, loop) if keep_mass else out


# ── edge deletion ───────────────────────────────────────────────────────────


#: How many edges to rebuild endpoint degrees for at a time. Purely a peak
#: memory knob; the arithmetic is identical at any block size.
_EDGE_ENDPOINT_BLOCK = 1 << 23


def _chunk_bounds(weights: Tensor, budget: int) -> list[tuple[int, int]]:
    """Split ``[0, len)`` into runs whose weights sum to at most ``budget``."""
    total = torch.cumsum(weights, 0)
    bounds, lo = [], 0
    n = int(weights.numel())
    while lo < n:
        base = int(total[lo - 1]) if lo else 0
        hi = int(torch.searchsorted(total, base + budget, right=True))
        hi = min(max(hi, lo + 1), n)
        bounds.append((lo, hi))
        lo = hi
    return bounds


def _common_neighbours(g: Graph, *, device: torch.device | str | None = None,
                       chunk_pairs: int = 8_000_000) -> tuple[Tensor, Tensor]:
    """Per edge: ``|N(u) & N(v)|`` and ``min(|N(u)|, |N(v)|)``.

    Shared by both operation families deliberately. Deletion reads the overlap
    as redundancy -- alternative two-hop routes exist, so the edge is cheap to
    lose. Contraction reads the same number as the count of parallel superedges
    a merge would collapse, which is most of what the merge saves. One
    implementation, so the two readings cannot drift apart.

    Vectorised because the obvious Python version does not survive a change of
    dataset. Its work is ``sum_e min(deg_u, deg_v)``, which is 8e6 set lookups
    on ogbn-arxiv and 1.1e10 on Reddit -- six seconds against roughly two hours,
    per call, with hundreds of calls in a sweep.

    The trick is that packing each directed edge as ``src * n + dst`` and
    sorting makes the adjacency a single sorted array, so testing whether ``w``
    neighbours ``v`` is one global ``searchsorted`` rather than a per-node
    segment search. Probing from the smaller of the two adjacency lists keeps
    the total work at ``sum_e min(deg_u, deg_v)``, and the edge range is chunked
    so the materialised probe list stays bounded regardless of degree skew.
    """
    n, m = g.num_nodes, g.num_edges
    if m == 0:
        return torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.float64)

    dev = torch.device(device) if device is not None else g.edge_index.device

    # Every directed pair, packed and sorted; within a source block the targets
    # are then ascending, which is what makes the membership test a bisection.
    #
    # The sort runs in HOST memory deliberately. A GPU radix sort of Reddit's
    # 114.6 million keys needs roughly three times the array live at once, which
    # peaks near 6 GB and leaves no room for the rest of a configuration. Host
    # memory is plentiful and the sort is a fraction of this function's runtime.
    cpu_row, cpu_col = g.edge_index[0].cpu(), g.edge_index[1].cpu()
    keys = torch.empty(2 * m, dtype=torch.int64)
    keys[:m] = cpu_row * n + cpu_col
    keys[m:] = cpu_col * n + cpu_row
    keys = keys.sort().values.to(dev)

    row32 = cpu_row.to(torch.int32).to(dev)
    col32 = cpu_col.to(torch.int32).to(dev)
    del cpu_row, cpu_col

    deg = torch.bincount(torch.div(keys, n, rounding_mode="floor"), minlength=n)
    indptr = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    indptr[1:] = deg.cumsum(0)

    pdeg = torch.empty(m, dtype=torch.int64, device=dev)
    block = max(1, _EDGE_ENDPOINT_BLOCK)
    for lo in range(0, m, block):
        r = row32[lo:lo + block].long()
        c = col32[lo:lo + block].long()
        pdeg[lo:lo + block] = torch.minimum(deg[r], deg[c])

    bounds = _chunk_bounds(pdeg, chunk_pairs)
    common = torch.zeros(m, dtype=torch.float64, device=dev)
    last = keys.numel() - 1

    for lo, hi in bounds:
        r = row32[lo:hi].long()
        c = col32[lo:hi].long()
        smaller = deg[r] <= deg[c]
        probe = torch.where(smaller, r, c)
        other = torch.where(smaller, c, r)
        del r, c, smaller
        pd = pdeg[lo:hi]
        total = int(pd.sum())
        if total == 0:
            continue
        eidx = torch.repeat_interleave(torch.arange(hi - lo, device=dev), pd)
        pos = torch.arange(total, device=dev) - (torch.cumsum(pd, 0) - pd)[eidx]
        w = keys[indptr[probe][eidx] + pos] % n             # neighbours of probe
        target = other[eidx] * n + w
        del w, pos, probe, other
        idx = torch.searchsorted(keys, target).clamp(max=last)
        hit = (keys[idx] == target).double()
        del idx, target
        common[lo:hi] = torch.zeros(hi - lo, dtype=torch.float64,
                                    device=dev).index_add_(0, eidx, hit)
        del eidx, hit

    out = common.cpu()
    smallest = pdeg.double().cpu()
    del common, pdeg, keys, indptr, deg, row32, col32
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out, smallest


def degree_preserving_weights(g: Graph, target_degree: Tensor, *, iters: int = 200
                              ) -> tuple[Tensor, dict[str, float]]:
    """Reweight a surviving edge set to restore the original degree sequence.

    Reweighting is an admissible operation and classical spectral sparsification
    uses it, but deletion here was run without it, which quietly handicapped the
    whole family: ``S`` fixes ``sqrt(deg)``, so changing every degree moves the
    operator's fixed point and the error compounds with depth. Restoring degrees
    restores the fixed point.

    Symmetric scaling, ``w_uv <- w_uv sqrt(t_u/d_u) sqrt(t_v/d_v)`` iterated. The
    stored edge count is untouched, so this is budget-neutral by construction.

    It is NOT always feasible, and the returned diagnostics say so rather than
    hiding it. A node left with no surviving edge cannot have any degree
    restored by any weighting, and at tight budgets that is most of the graph --
    on ogbn-arxiv at budget 0.60 it is 77190 of 169343 nodes. Report
    ``isolated`` and ``mean_error`` beside any result that uses this.
    """
    n, m = g.num_nodes, g.num_edges
    if m == 0:
        return torch.zeros(0, dtype=g.x.dtype), {
            "isolated": float(n), "mean_error": float("nan"), "feasible": 0.0}

    row, col = g.edge_index[0], g.edge_index[1]
    target = target_degree.double()
    w = (torch.ones(m, dtype=torch.float64) if g.edge_weight is None
         else g.edge_weight.double().clone())

    for _ in range(iters):
        cur = torch.zeros(n, dtype=torch.float64).index_add_(0, row, w).index_add_(0, col, w)
        scale = (target.clamp_min(1e-12) / cur.clamp_min(1e-12)).sqrt()
        w = w * scale[row] * scale[col]

    cur = torch.zeros(n, dtype=torch.float64).index_add_(0, row, w).index_add_(0, col, w)
    reachable = cur > 0
    err = ((cur[reachable] - target[reachable]).abs()
           / target[reachable].clamp_min(1e-12)).mean()
    return w.to(g.x.dtype), {
        "isolated": float((~reachable).sum()),
        "mean_error": float(err),
        "feasible": float(reachable.float().mean()),
    }


def _redundancy(g: Graph, device=None) -> Tensor:
    """Neighbourhood overlap per edge, divided by superedge weight.

    High overlap means alternative two-hop routes exist, so the edge is cheap
    to lose. A bridge has overlap 0. Dividing by the weight protects
    superedges that stand for many original edges.
    """
    if g.num_edges == 0:
        return torch.zeros(0, dtype=torch.float64)
    common, smallest = _common_neighbours(g, device=device)
    w = (torch.ones(g.num_edges, dtype=g.x.dtype)
         if g.edge_weight is None else g.edge_weight).double()
    return common / (smallest - 1.0).clamp_min(1.0) / w


@dataclass(frozen=True)
class SparsifyResult:
    """A thinned graph plus the sampling record needed to reweight it.

    ``keep_prob`` is the inclusion probability of each SURVIVING edge under the
    sampling scheme that produced it -- exact for ``random``, and the
    conditional-Poisson approximation of :func:`inclusion_probabilities` for
    every scored strategy, because the sampler draws a fixed-size sample
    without replacement and that design has no closed-form inclusion
    probability. A strategy that produced no score reports ``None`` rather than
    a fabricated one.

    Horvitz-Thompson reweighting divides by this. With an exact inclusion
    probability that estimator is unbiased; with an approximate one it is
    approximately unbiased, and the residual bias is not quantified here. Say
    "approximately unbiased" of any arm reweighted this way.
    """

    graph: Graph
    num_deleted: int
    keep_prob: Tensor | None = None
    #: Whatever the scoring strategy wants on the record -- for effective
    #: resistance, the solver residual, its iteration count and the Foster
    #: ratio. Empty for a strategy with nothing to declare. This exists so a
    #: sweep can journal the health of the score it sampled by, rather than
    #: discovering months later that a baseline arm was an expensive random
    #: control because its solve never converged.
    diagnostics: dict[str, float] | None = None


#: Every entry returns ``(per-edge weight, diagnostics)``. The weight rises
#: with how deletable an edge is; the dict may be empty but never absent, so a
#: caller never has to know which strategies report and which do not.
def _score_random(g: Graph, device=None, **options) -> tuple[Tensor, dict]:
    return torch.ones(g.num_edges, dtype=torch.float64), {}


def _score_redundancy(g: Graph, device=None, **options) -> tuple[Tensor, dict]:
    # +0.05 keeps a bridge (overlap 0) at a small but non-zero deletion weight
    # rather than at negative infinity, which would make the order degenerate.
    return _redundancy(g, device=device) + 0.05, {}


def _score_resistance(g: Graph, device=None, **options) -> tuple[Tensor, dict]:
    # Imported lazily so `reduce` never imports `baselines` at module scope.
    # The dependency between the two modules is meant to run one way only --
    # baselines reproduces published work and may reasonably lean on reduce's
    # primitives, but reduce is this thesis's own compressor and must not
    # gain a hard dependency on the reproduction it is merely allowed to cite.
    from .baselines import resistance_keep_score

    return resistance_keep_score(g, device=device, **options)


def _score_dspar(g: Graph, device=None, **options) -> tuple[Tensor, dict]:
    # Lazily, for the same one-way dependency as `_score_resistance`.
    from .baselines import dspar_keep_score

    return dspar_keep_score(g, device=device, **options)


#: Deletion strategy name -> ``(per-edge weight, diagnostics)``. For most
#: strategies the weight rises with how DELETABLE an edge is; for those named
#: in :data:`KEEP_WEIGHTED` it rises with how worth KEEPING the edge is, and
#: :func:`sparsify` samples the survivors instead of the deletions.
DELETION_SCORES: dict[str, object] = {
    "random": _score_random,
    "redundancy": _score_redundancy,
    "resistance": _score_resistance,
    "dspar": _score_dspar,
}

#: Strategies whose score is a keep weight rather than a deletion weight.
#: Effective resistance is here because Spielman-Srivastava define their
#: sampler on the keep side, and an arm that claims to reproduce a published
#: method has to reproduce the distribution it samples from. This study's own
#: heuristics stay on the deletion side, where "delete the most redundant
#: edges" is the intended semantics and no unbiasedness is claimed for them.
KEEP_WEIGHTED: frozenset[str] = frozenset({"resistance", "dspar"})


def inclusion_probabilities(weight: Tensor, size: int) -> Tensor:
    """Approximate first-order inclusion probabilities for Gumbel top-k.

    Gumbel top-k over ``log(weight)`` is exactly successive sampling without
    replacement with probability proportional to ``weight``. Its exact
    inclusion probabilities have no closed form, so this returns the standard
    Poisson-equivalent approximation

        ``pi_e = 1 - exp(-theta * weight_e)``,

    with ``theta > 0`` solved by bisection so that ``sum_e pi_e == size``. That
    is the conditional-Poisson design with matched expected sample size: it is
    exact in the Poisson limit, monotone in the weight, correctly saturates at
    one for a dominant edge, and sums to the sample size by construction.

    Unlike an ad-hoc complement rule, ``q * (total - score_e) / sum``, which is
    not an inclusion probability of anything -- it is decreasing in the score
    and normalised to the right total, which is enough to look plausible and
    not enough to be right -- this one is validated against the Monte-Carlo
    inclusion frequencies of the sampler that actually runs.

    It is still an APPROXIMATION and must be described as one wherever
    Horvitz-Thompson weights built from it are reported.
    ``tests/test_invariants.py`` checks it against Monte-Carlo inclusion
    frequencies of the actual sampler.
    """
    m = int(weight.numel())
    size = max(0, min(int(size), m))
    w = weight.double().clamp_min(0.0)
    if size == 0:
        return torch.zeros(m, dtype=torch.float64)
    if size == m:
        return torch.ones(m, dtype=torch.float64)

    scale = float(w.mean().clamp_min(1e-300))
    lo, hi = 1e-12 / scale, 1.0 / scale
    while float((1.0 - torch.exp(-hi * w)).sum()) < size:
        hi *= 2.0
        if hi > 1e300:                  # every mass on edges of weight zero
            break
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if float((1.0 - torch.exp(-mid * w)).sum()) < size:
            lo = mid
        else:
            hi = mid
    return (1.0 - torch.exp(-((lo + hi) / 2.0) * w)).clamp(1e-6, 1.0)


def sparsify(g: Graph, num_deletions: int, *, generator: torch.Generator | None = None,
             random_order: bool = False, deletion: str | None = None,
             score_device=None,
             deletion_options: dict | None = None) -> SparsifyResult:
    """Delete edges, sampling without replacement with weight rising in the score.

    Gumbel top-k rather than a hard top-k. The deterministic variant strips
    every triangle-rich edge simultaneously and fragments the graph; sampling
    measurably preserves connectivity and lowers propagation error.

    A strategy named in :data:`KEEP_WEIGHTED` returns a KEEP weight, and the
    survivors are drawn with it; every other strategy returns a deletion weight
    and the deleted set is drawn instead. The two are not each other's
    complement at a fixed sample size, so which side a published method defines
    decides which side must be sampled.

    The reported inclusion probability comes from
    :func:`inclusion_probabilities` -- a conditional-Poisson approximation to
    the sampler actually used, not an exact quantity. Any result relying on it,
    which means anything reweighted by ``inverse_prob``, must say so.

    ``random`` is a genuine special case, not a workaround. It stays in
    :data:`DELETION_SCORES` because the registry is also how a caller
    validates a ``--deletions`` name and every scored strategy must offer one
    finite weight per edge, but ``sparsify`` never routes it through that
    weight: a uniform score fed through Gumbel noise IS a uniform random
    permutation, only reached by a longer path that consumes the generator's
    stream differently than :func:`torch.randperm` does. ``random`` is this
    study's matched-cost control for deletion, and the reported result --
    redundancy-weighted sampling beats it at every budget -- is only
    reproducible from a recorded seed if that seed always draws the SAME
    permutation, not merely one drawn from the same distribution. So its
    inclusion probability is also exact rather than approximated: simple
    random sampling without replacement gives every element the same
    inclusion probability, ``q / m``.
    """
    m = g.num_edges
    num_deletions = max(0, min(num_deletions, m))
    if num_deletions == 0:
        # Nothing is deleted, so the strategy is never consulted: no solve
        # runs, and there is no diagnostic to report because no score exists.
        # A caller matching arms can read this as "the deletion strategy did
        # not participate in this configuration".
        return SparsifyResult(g, 0, None, {})

    _, strategy = _arms(random_order, None, deletion)
    if strategy not in DELETION_SCORES:
        raise ValueError(f"unknown deletion strategy: {strategy!r}")

    diagnostics: dict[str, float] = {}
    q = m - num_deletions
    keep_side = strategy in KEEP_WEIGHTED

    if strategy == "random":
        order = torch.randperm(m, generator=generator)
        keep = torch.ones(m, dtype=torch.bool)
        keep[order[:num_deletions]] = False
        # simple random sampling without replacement: every element has the
        # same inclusion probability by symmetry, exactly, not approximately
        keep_prob = torch.full((q,), q / m, dtype=torch.float64)
    else:
        score, diagnostics = DELETION_SCORES[strategy](
            g, score_device, **(deletion_options or {}))
        score = score.double()
        gumbel = -torch.log(
            -torch.log(torch.rand(m, generator=generator, dtype=torch.float64) + 1e-12)
            + 1e-12
        )
        order = torch.argsort(torch.log(score.clamp_min(1e-12)) + gumbel, descending=True)
        keep = torch.zeros(m, dtype=torch.bool)
        if keep_side:
            # the score says what to KEEP, so the top of the order survives
            keep[order[:q]] = True
            keep_prob = inclusion_probabilities(score, q)[keep]
        else:
            keep[order[num_deletions:]] = True
            keep_prob = (1.0 - inclusion_probabilities(score, num_deletions))[keep]
        keep_prob = keep_prob.clamp(1e-6, 1.0)

    diagnostics = dict(diagnostics)
    diagnostics["keep_weighted"] = float(keep_side)

    return SparsifyResult(
        Graph(
            g.edge_index[:, keep],
            g.x,
            g.num_nodes,
            None if g.edge_weight is None else g.edge_weight[keep],
            g.self_loop,
        ),
        int(num_deletions),
        keep_prob,
        diagnostics,
    )


# ── the endpoint no budget can ask for ──────────────────────────────────────


def edgeless(g: Graph) -> Reduction:
    """Delete every edge, merge nothing: the graph the fidelity branch tends to.

    Not reachable through :func:`compress`, and deliberately so. A budget names
    a resource ratio, and the smallest ratio any deletion can buy is this
    graph's sparsification floor -- 0.5034 on Reddit's memory budget, 0.0666 on
    its runtime budget -- so asking for the edge-free point through a budget
    either lands above it or asks for something the cost model prices below its
    own floor. It is constructed instead.

    It exists because the saturating candidate for the fidelity branch has a
    lower asymptote that the study has never measured. Fitted freely that
    asymptote runs to -47 and -6800, so the saturating branch and the
    logarithm cannot be compared at all until this one accuracy is in hand.

    The operator is exactly the identity: degrees include the self-loop, so
    ``D^-1/2 (A + I) D^-1/2`` with ``A = 0`` divides one by one. The model is
    then an MLP on the node features, which is what "every edge removed" has to
    mean for a message-passing network. Any self-loop mass the caller's graph
    carries is preserved, and cancels the same way.
    """
    return Reduction(
        graph=Graph(
            torch.zeros(2, 0, dtype=torch.int64, device=g.edge_index.device),
            g.x, g.num_nodes, None, g.self_loop),
        assignment=torch.arange(g.num_nodes, device=g.edge_index.device),
        n_original=g.num_nodes,
        m_original=g.num_edges,
        num_contractions=0,
        num_deletions=g.num_edges,
        # The arm asked for no budget, so there is none to miss. `reached` is
        # about a target, and this one is its own target.
        reached=True,
    )


# ── the two together, under a budget ────────────────────────────────────────


def compress(g: Graph, *, budget_ratio: float, mix: float, cost_fn,
             generator: torch.Generator | None = None,
             random_order: bool = False, matching: str | None = None,
             deletion: str | None = None, score_device=None,
             quotient: str = "unit", reweight: str = "none",
             schedule: ContractionSchedule | None = None,
             deletion_options: dict | None = None) -> Reduction:
    """Reduce ``g`` until it costs ``budget_ratio * cost(g)``.

    ``mix`` is the share of the REQUIRED COST SAVING that contraction must
    deliver: 0 is pure deletion, 1 is pure contraction. Defining it on cost
    rather than on a node or edge percentage is the whole point -- the same
    ``mix`` then means the same split of compute at every budget, so curves
    taken at different budgets are comparable.

    The merge count is searched, not predicted. Contraction saves far more than
    its node term: it also drops intra-cluster edges and merges parallel
    superedges. On ogbn-arxiv an open-loop schedule aiming at 0.70 lands at
    0.35, which would silently give the coarsening arm twice the compute of the
    deletion arm. Deletion then closes the remainder in closed form, since cost
    is linear in ``|E|``.

    If the remainder needs more deletions than the coarse graph has edges, the
    budget lies below this graph's sparsification floor. Every edge is deleted
    and ``reached`` is False. Report that as a budget below the minimum
    reachable budget; it is a result, not a failure.

    ``reweight`` selects the post-deletion repair step, and is BUDGET-NEUTRAL
    by construction in every mode: it moves edge weights, never the stored
    edge count, so the achieved cost is identical with or without it.

    ``"none"``
        No repair. What every deletion strategy other than effective
        resistance has been run under so far.
    ``"degree"``
        Symmetric scaling that restores the original degree sequence as
        closely as the surviving support allows -- see
        :func:`degree_preserving_weights`.
    ``"inverse_prob"``
        Horvitz-Thompson: divide each survivor by its own inclusion
        probability. Reweighting is the second half of effective-resistance
        sparsification, so this is what makes that reproduction a fair baseline
        rather than a straw man missing it. The inclusion probability is
        approximate (see :func:`inclusion_probabilities`), so the estimator is
        approximately rather than exactly unbiased. Requires a deletion
        strategy that reports a ``keep_prob`` (every scored strategy does; see
        :func:`sparsify`).

    Pass ``schedule`` to reuse one matching across many budgets and mixes, and
    ``deletion_options`` to reach the scoring strategy's own knobs -- the
    effective-resistance solve's ``dim``, ``iters`` and ``tol``. Whatever that
    strategy reports back arrives in :attr:`Reduction.deletion_report`.
    """
    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must lie in [0, 1]")
    if reweight not in ("none", "degree", "inverse_prob"):
        raise ValueError(
            f"reweight must be 'none', 'degree' or 'inverse_prob', got {reweight!r}")

    matching, deletion = _arms(random_order, matching, deletion)
    n, m, d = g.num_nodes, g.num_edges, g.dim
    c0 = cost_fn(n, m, d)
    required = max(0.0, (1.0 - budget_ratio) * c0)

    if required <= 0.0:
        return Reduction(
            graph=g, assignment=torch.arange(n, dtype=torch.int64),
            n_original=n, m_original=m, num_contractions=0, num_deletions=0,
        )

    if schedule is None:
        schedule = contraction_schedule(
            g, generator=generator, matching=matching, cost_fn=cost_fn,
            score_device=score_device, quotient=quotient,
        )

    n_merge = _merges_for_saving(schedule, mix * required, cost_fn, c0)
    if n_merge == 0:
        # Pure deletion. Short-circuited so the original edge ordering and
        # absent weights survive untouched rather than round-tripping through
        # an identity coarsening.
        red = Reduction(graph=g, assignment=torch.arange(n, dtype=torch.int64),
                        n_original=n, m_original=m,
                        num_contractions=0, num_deletions=0)
    else:
        red = schedule.reduction(n_merge)
    v_c, m_c = red.graph.num_nodes, red.graph.num_edges

    # deletion closes whatever contraction did not: cost is linear in |E|
    spent = c0 - cost_fn(v_c, m_c, d)
    remaining = max(0.0, required - spent)
    per_edge = cost_fn(v_c, 1, d) - cost_fn(v_c, 0, d)
    wanted = remaining / per_edge if per_edge > 0 else 0.0
    n_del = min(int(round(wanted)), m_c)

    sampled = sparsify(
        red.graph, n_del, generator=generator, deletion=deletion,
        score_device=score_device, deletion_options=deletion_options,
    )
    sparse_graph, done = sampled.graph, sampled.num_deleted

    reweight_report: dict[str, float] | None = None
    if done and reweight == "degree":
        # Budget-neutral: the stored edge count is unchanged, so the achieved
        # cost is identical with or without this step.
        target = degrees(red.graph) - (
            red.graph.self_loop if red.graph.self_loop is not None
            else torch.ones(red.graph.num_nodes, dtype=red.graph.x.dtype))
        w, reweight_report = degree_preserving_weights(sparse_graph, target)
        sparse_graph = Graph(sparse_graph.edge_index, sparse_graph.x,
                             sparse_graph.num_nodes, w, sparse_graph.self_loop)
    elif done and reweight == "inverse_prob" and sampled.keep_prob is not None:
        # Horvitz-Thompson: dividing by the inclusion probability makes the
        # sampled Laplacian unbiased for the original. Also budget-neutral.
        base = (torch.ones(sparse_graph.num_edges, dtype=torch.float64)
                if sparse_graph.edge_weight is None
                else sparse_graph.edge_weight.double())
        w = (base / sampled.keep_prob.clamp_min(1e-6)).to(sparse_graph.x.dtype)
        # `.mean()`/`.max()` reject an empty tensor rather than returning a
        # vacuous value, and an empty survivor set is reachable: at a budget
        # below this graph's sparsification floor every edge is deleted.
        reweight_report = {
            "mean_weight": float(w.double().mean()) if w.numel() else 0.0,
            "max_weight": float(w.double().max()) if w.numel() else 0.0,
        }
        sparse_graph = Graph(sparse_graph.edge_index, sparse_graph.x,
                             sparse_graph.num_nodes, w, sparse_graph.self_loop)

    return Reduction(
        graph=sparse_graph,
        assignment=red.assignment,
        n_original=n,
        m_original=m,
        num_contractions=red.num_contractions,
        num_deletions=done,
        reached=wanted <= m_c + 0.5,
        reweight=reweight_report,
        deletion_report=sampled.diagnostics,
    )


def _merges_for_saving(schedule: ContractionSchedule, want: float, cost_fn,
                       c0: float) -> int:
    """Smallest-error merge count whose coarsening saves ``want``.

    Exponential search for a bracket, then bisection. The exponential phase
    matters: at small ``mix`` the answer is a handful of merges, and probing
    the full node range would run the union-find over the whole edge list for
    nothing.

    Termination keys on the node count, NOT on ``schedule.exhausted``. Those
    are different questions, and conflating them silently turns contraction
    arms into deletion arms. ``exhausted`` means the schedule can produce no
    FURTHER events; it says nothing about the events it has already produced,
    which remain perfectly usable. A check on it at the top of the doubling
    loop returns ``hi`` -- on the first iteration, one. The second ``compress``
    call to share an exhausted schedule then gets a single merge, deletion
    closes the entire budget, and the run is journalled as ``mix=1.0`` with a
    cluster-constant ceiling of exactly 1.0000 because nothing is merged.
    Observed with that check on Reddit's runtime budget, two Loukas arms
    sharing one depth-capped schedule report 168 226 contractions and then 1.
    No recorded journal carries that signature.

    ``counts`` clamps its argument to the events that exist, so probing past
    them is cheap and ``saving`` simply plateaus; the bisection then lands on
    the largest useful merge count by itself.
    """
    if want <= 0.0 or schedule.graph.num_nodes < 2:
        return 0
    d = schedule.graph.dim
    top = schedule.graph.num_nodes - 1

    def saving(k: int) -> float:
        v, e = schedule.counts(k)
        return c0 - cost_fn(v, e, d)

    lo, hi = 0, 1
    while saving(hi) < want:
        if hi >= top:
            return top                      # the whole schedule cannot save it
        lo, hi = hi, min(hi * 2, top)

    while hi - lo > 1:
        mid = (lo + hi) // 2
        if saving(mid) < want:
            lo = mid
        else:
            hi = mid
    return lo if abs(saving(lo) - want) <= abs(saving(hi) - want) else hi
