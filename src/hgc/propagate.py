"""Normalised propagation, restriction and lifting.

The reference implementation for the whole project. Every claim in the thesis
is measured against quantities produced here, so the invariants in
``tests/test_invariants.py`` guard this module in particular.

Convention, fixed and not to be changed silently:

*   ``S = D^-1/2 (A + I) D^-1/2``, self-loops included in the degree.
*   Execution order is transform-first, so the cost model's edge term carries
    ``d_out``. This module performs no transform, but the convention is stated
    here because it is what the cost model in :mod:`hgc.cost` assumes.
*   Errors are always measured in the ORIGINAL node space, after lifting.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = [
    "Graph",
    "normalised_adjacency",
    "propagate",
    "lift",
    "degrees",
    "degree_scale",
    "restrict_degree",
    "lift_degree",
]


@dataclass(frozen=True)
class Graph:
    """An undirected attributed graph.

    ``edge_index`` is ``[2, m]`` and stores each undirected edge ONCE, in the
    ``row < col`` orientation. Both directions are materialised only inside
    :func:`normalised_adjacency`. Keeping one orientation here removes a whole
    class of double-counting bugs in the cost model, where ``|E|`` must mean a
    definite thing.
    """

    edge_index: Tensor  # [2, m], int64, row < col
    x: Tensor  # [n, d], float
    num_nodes: int
    edge_weight: Tensor | None = None  # [m], float, defaults to ones
    #: Per-node self-loop weight, defaulting to one. A coarse graph built by the
    #: mass-preserving quotient carries the cluster's internal edge mass here
    #: instead of discarding it, which is what makes its operator the exact
    #: Galerkin projection of the original. Stored separately because it is a
    #: diagonal, not an entry of ``edge_index``.
    self_loop: Tensor | None = None  # [n], float

    @property
    def num_edges(self) -> int:
        """Undirected edge count. A message crosses each of these twice."""
        return int(self.edge_index.size(1))

    @property
    def dim(self) -> int:
        return int(self.x.size(1))

    def validate(self) -> None:
        assert self.edge_index.dim() == 2 and self.edge_index.size(0) == 2
        assert self.edge_index.dtype == torch.int64
        assert self.x.size(0) == self.num_nodes
        if self.num_edges:
            row, col = self.edge_index
            assert bool((row < col).all()), "edge_index must be stored row < col"
            assert int(self.edge_index.max()) < self.num_nodes
        if self.edge_weight is not None:
            assert self.edge_weight.size(0) == self.num_edges
        if self.self_loop is not None:
            assert self.self_loop.size(0) == self.num_nodes
            assert bool((self.self_loop > 0).all()), "self-loop mass must be positive"


def normalised_adjacency(g: Graph) -> Tensor:
    """Build ``S = D^-1/2 (A + I) D^-1/2`` as a sparse CSR tensor.

    Symmetric by construction, with eigenvalues in ``(-1, 1]``. The vector
    ``sqrt(deg)`` is an exact eigenvector with eigenvalue 1; that identity is
    the sharpest available check that the normalisation is right, and it is
    asserted in the test suite.
    """
    n = g.num_nodes
    device, dtype = g.x.device, g.x.dtype

    w = (
        torch.ones(g.num_edges, device=device, dtype=dtype)
        if g.edge_weight is None
        else g.edge_weight.to(device=device, dtype=dtype)
    )
    row, col = g.edge_index[0].to(device), g.edge_index[1].to(device)

    # both directions, plus the self-loop
    loop = torch.arange(n, device=device)
    loop_w = (torch.ones(n, device=device, dtype=dtype) if g.self_loop is None
              else g.self_loop.to(device=device, dtype=dtype))
    src = torch.cat([row, col, loop])
    dst = torch.cat([col, row, loop])
    val = torch.cat([w, w, loop_w])

    deg = torch.zeros(n, device=device, dtype=dtype).index_add_(0, src, val)
    dinv = deg.clamp_min(torch.finfo(dtype).tiny).rsqrt()
    val = val * dinv[src] * dinv[dst]

    return torch.sparse_coo_tensor(
        torch.stack([src, dst]), val, (n, n), device=device, dtype=dtype
    ).coalesce().to_sparse_csr()


def propagate(s: Tensor, x: Tensor, k: int) -> list[Tensor]:
    """Return ``[X, SX, S^2 X, ..., S^k X]``.

    The list is indexed by depth, so ``out[0] is x`` and ``out[k]`` is the
    representation after ``k`` rounds of message passing. Depth is radius: the
    entry ``(S^k)_ij`` is non-zero exactly when a walk of length at most ``k``
    joins ``i`` and ``j``.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    out = [x]
    h = x
    for _ in range(k):
        h = torch.sparse.mm(s, h)
        out.append(h)
    return out


def lift(h_coarse: Tensor, assignment: Tensor) -> Tensor:
    """Map a coarse representation back to the original node space.

    ``assignment[i]`` is the supernode containing original node ``i``; every
    member receives its supernode's vector. This is the lifting operator ``P``.
    Comparing an uncompressed and a coarsened representation is only defined
    after this step.

    Pairing this with an averaging restriction is ONE convention, and on a
    degree-heterogeneous graph it is a bad one -- see :func:`lift_degree`.
    """
    return h_coarse.index_select(0, assignment)


# ── the degree-consistent restriction/lifting pair ──────────────────────────
#
# The averaging/broadcast pair above ignores the geometry the propagation
# operator actually lives in. ``S`` fixes the vector ``sqrt(deg)``: that is its
# eigenvector of eigenvalue 1, so it is what every representation relaxes
# toward with depth. A supernode absorbing a cluster inherits the cluster's
# whole degree, so it carries ``sqrt(sum_i deg_i)``, while each member of that
# cluster should carry only ``sqrt(deg_i)``. Broadcasting therefore inflates a
# cluster of size c by roughly ``sqrt(c)``, and on ogbn-arxiv, where matching
# produces clusters of several hundred nodes, that is a factor of thousands in
# squared error -- large enough to make coarsening look untenable for reasons
# that have nothing to do with coarsening.
#
# The pair below fixes it by construction. ``P`` distributes a supernode's
# value across its members in proportion to ``sqrt(deg_i)``, normalised so that
# ``P`` is an isometry and ``R = P^T``. The vector ``sqrt(deg)`` then lies
# exactly in the range of ``P``, so the operator's own fixed point survives a
# round trip unchanged. That identity is the sharpest check on this pair and is
# asserted in the test suite.
#
# Both conventions are kept. The thesis treats ``R`` and ``P`` as independent
# operators whose choice is ablated rather than assumed, and this is the
# ablation.


def degrees(g: Graph) -> Tensor:
    """Degree including the self-loop, matching :func:`normalised_adjacency`."""
    w = (torch.ones(g.num_edges, device=g.x.device, dtype=g.x.dtype)
         if g.edge_weight is None else g.edge_weight.to(g.x.dtype))
    deg = (torch.ones(g.num_nodes, device=g.x.device, dtype=g.x.dtype)
           if g.self_loop is None else g.self_loop.to(g.x.dtype).clone())
    if g.num_edges:
        row, col = g.edge_index[0].to(g.x.device), g.edge_index[1].to(g.x.device)
        deg.index_add_(0, row, w).index_add_(0, col, w)
    return deg


def degree_scale(assignment: Tensor, deg: Tensor, num_coarse: int) -> Tensor:
    """Per-node column scale ``sqrt(deg_i / sum_{j in cluster(i)} deg_j)``.

    The single column of ``P`` belonging to node ``i``. Each cluster's entries
    form a unit vector, which is what makes ``P`` an isometry.
    """
    mass = torch.zeros(num_coarse, device=deg.device, dtype=deg.dtype)
    mass.index_add_(0, assignment, deg)
    return (deg / mass.index_select(0, assignment)).sqrt().unsqueeze(1)


def restrict_degree(h: Tensor, assignment: Tensor, scale: Tensor,
                    num_coarse: int) -> Tensor:
    """``R h = P^T h``: the degree-weighted restriction."""
    out = torch.zeros(num_coarse, h.size(1), device=h.device, dtype=h.dtype)
    return out.index_add_(0, assignment, h * scale)


def lift_degree(h_coarse: Tensor, assignment: Tensor, scale: Tensor) -> Tensor:
    """``P h_c``: lifting that respects the degree geometry."""
    return h_coarse.index_select(0, assignment) * scale
