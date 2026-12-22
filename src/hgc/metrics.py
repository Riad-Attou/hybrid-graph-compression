"""Preservation metrics.

Two families, deliberately kept apart:

*   propagation fidelity  -- are the points in the right PLACE
*   representation geometry -- is the cloud the right SHAPE

Plus the connectivity diagnostics, which are not optional. Geometry read on its
own is misleading: edge deletion can raise effective rank by isolating nodes,
so the graph looks more diverse precisely because the computation it was meant
to approximate has been destroyed.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "relative_error",
    "propagation_error_by_depth",
    "singular_values",
    "normalised_spectrum",
    "effective_rank",
    "effective_rank_of",
    "stable_rank",
    "stable_rank_of",
    "js_divergence",
    "gram_distortion",
    "linear_cka",
    "dirichlet_energy",
    "connectivity",
]

_EPS = 1e-12


# ── propagation fidelity ────────────────────────────────────────────────────


def relative_error(h: Tensor, h_hat: Tensor) -> float:
    """Relative squared Frobenius error, the summand of ``L_prop``.

    Scale-free, so 0.05 means the same thing on any graph.
    """
    num = torch.linalg.matrix_norm(h - h_hat) ** 2
    den = torch.linalg.matrix_norm(h) ** 2 + _EPS
    return float(num / den)


def propagation_error_by_depth(
    h_list: list[Tensor], h_hat_list: list[Tensor]
) -> list[float]:
    """Per-depth error for ``k = 1 .. K``, depth 0 excluded.

    Report the whole curve, never only the aggregate. The two operation
    families cross: deletion is more faithful at one step and less faithful
    several steps later, and an aggregate hides exactly that.
    """
    if len(h_list) != len(h_hat_list):
        raise ValueError("depth mismatch between reference and compressed")
    return [relative_error(a, b) for a, b in zip(h_list[1:], h_hat_list[1:])]


# ── representation geometry ─────────────────────────────────────────────────


def singular_values(h: Tensor) -> Tensor:
    """Singular values of ``h``, descending.

    Uses the ``d x d`` Gram matrix because ``n >> d`` here; the eigenvalues of
    ``H^T H`` are the squared singular values of ``H``.
    """
    gram = (h.T @ h).double()
    gram = 0.5 * (gram + gram.T)  # kill asymmetry from float error
    eig = torch.linalg.eigvalsh(gram).flip(0)
    return eig.clamp_min(0).sqrt()


def normalised_spectrum(sigma: Tensor) -> Tensor:
    return sigma / (sigma.sum() + _EPS)


def effective_rank_of(sigma: Tensor) -> float:
    """:func:`effective_rank` from an already-computed spectrum.

    A sweep reads several measures off the same representation, and recomputing
    the Gram decomposition once per measure is the dominant cost at real-graph
    width. Both entry points exist so that cannot drift into two definitions.
    """
    q = normalised_spectrum(sigma)
    q = q[q > _EPS]
    return float(torch.exp(-(q * q.log()).sum()))


def stable_rank_of(sigma: Tensor) -> float:
    """:func:`stable_rank` from an already-computed spectrum."""
    return float((sigma**2).sum() / (sigma[0] ** 2 + _EPS))


def effective_rank(h: Tensor) -> float:
    """``exp`` of the entropy of the normalised spectrum.

    Read it as "how many directions the point cloud actually occupies". Equal
    singular values give ``d``; total collapse gives 1.
    """
    return effective_rank_of(singular_values(h))


def stable_rank(h: Tensor) -> float:
    """``||H||_F^2 / sigma_1^2``. Cheaper, and dominated by the leading direction."""
    return stable_rank_of(singular_values(h))


def js_divergence(p: Tensor, q: Tensor) -> float:
    """Jensen-Shannon divergence in bits between two normalised spectra."""
    p, q = p.double(), q.double()
    m = 0.5 * (p + q)
    term = 0.0
    for a in (p, q):
        mask = a > _EPS
        term += 0.5 * float((a[mask] * (a[mask] / m[mask]).log()).sum())
    return max(term, 0.0) / float(torch.log(torch.tensor(2.0)))


def linear_cka(h: Tensor, h_hat: Tensor) -> float:
    """Centred linear CKA between two representations of the SAME nodes.

    Effective rank cannot be a geometry objective on its own: it reads only
    singular values, so permuting which node receives which representation
    leaves it completely unchanged while assigning every node the wrong vector.
    CKA compares the centred representational similarity matrices, so it is
    sensitive to that alignment.

    Computed through ``d x d`` products rather than the ``n x n`` Gram matrix,
    so it is exact rather than sampled and costs nothing at real graph sizes.
    Returns 1 for identical geometry up to isotropic scaling and rotation.
    """
    a = (h - h.mean(0, keepdim=True)).double()
    b = (h_hat - h_hat.mean(0, keepdim=True)).double()
    cross = a.T @ b
    num = float((cross**2).sum())
    da = float(((a.T @ a) ** 2).sum())
    db = float(((b.T @ b) ** 2).sum())
    den = (da * db) ** 0.5
    return num / den if den > _EPS else 0.0


def gram_distortion(h: Tensor, h_hat: Tensor, sample: int | None = 2048,
                    generator: torch.Generator | None = None) -> float:
    """``||H_hat H_hat^T - H H^T||_F / ||H H^T||_F`` on a node sample.

    Sees pairwise geometry the spectrum cannot. Sampled because the full Gram
    is ``n x n``; pass ``sample=None`` to force the exact computation on small
    graphs.
    """
    n = h.size(0)
    if sample is not None and sample < n:
        idx = torch.randperm(n, generator=generator, device=h.device)[:sample]
        h, h_hat = h.index_select(0, idx), h_hat.index_select(0, idx)
    g = h @ h.T
    g_hat = h_hat @ h_hat.T
    return float(torch.linalg.matrix_norm(g_hat - g) / (torch.linalg.matrix_norm(g) + _EPS))


# ── smoothness and connectivity ─────────────────────────────────────────────


#: Element budget for anything that gathers one row of ``h`` per edge. Such a
#: tensor is ``[|E|, d]``, which is 19 GB on a graph with forty million edges at
#: width 128 -- the quantity itself is a scalar, so it is summed in blocks
#: instead. The result is exact, not approximated.
_EDGE_BLOCK_ELEMS = 1 << 26


def edge_blocks(num_edges: int, width: int, elems: int = _EDGE_BLOCK_ELEMS) -> range:
    """Start offsets for edge-wise blocks that respect the element budget.

    Read the block width back off the returned range's ``.step`` rather than
    recomputing it at the call site. Every caller needs both the offsets and
    the width, and the ones that recomputed ``1 << 26 // width`` by hand were
    one edit to :data:`_EDGE_BLOCK_ELEMS` away from striding past their own
    blocks -- silently, since the arithmetic stays plausible either way.

    ``elems`` is the budget in ELEMENTS, not bytes, so a float64 caller pays
    twice the memory of a float32 one at the same setting. Lower it where the
    per-edge row is double precision: the block temporary is the peak
    allocation of the whole routine, and the arithmetic is identical at any
    block size.
    """
    step = max(1, elems // max(width, 1))
    return range(0, num_edges, step)


def dirichlet_energy(edge_index: Tensor, deg: Tensor, h: Tensor) -> float:
    """Normalised Dirichlet energy on this graph's own edge set.

    Decay toward zero with depth is oversmoothing. Because it is measured on
    each graph's own edges, the value for a coarsened graph is not strictly
    like-for-like with the original: a useful diagnostic, a risky objective.
    """
    if edge_index.numel() == 0:
        return 0.0
    row, col = edge_index
    inv = deg.clamp_min(_EPS).rsqrt().unsqueeze(1)
    m, d = int(row.numel()), int(h.size(1))

    energy = h.new_zeros(())
    step = max(1, _EDGE_BLOCK_ELEMS // max(d, 1))
    for lo in edge_blocks(m, d):
        r, c = row[lo:lo + step], col[lo:lo + step]
        diff = h[r] * inv[r] - h[c] * inv[c]
        energy = energy + (diff**2).sum()
    return float(energy / (torch.linalg.matrix_norm(h) ** 2 + _EPS))


def connectivity(edge_index: Tensor, num_nodes: int) -> dict[str, int | float]:
    """Component count, isolated nodes, and the largest component's share.

    Always report these next to any rank number. A rank ratio above 1 together
    with a component count above 1 is the degenerate case, not preserved
    diversity.

    Label propagation with pointer jumping rather than a Python union-find:
    every node takes the smallest label in its neighbourhood, then chains are
    collapsed by repeated squaring. Both steps are whole-tensor operations, so
    this is bounded by ``O(log n)`` passes over the edge list instead of one
    Python iteration per edge -- which is the difference between half a second
    and half a minute once an edge list reaches tens of millions.
    """
    if num_nodes == 0:
        return {"components": 0, "isolated": 0, "largest": 0, "largest_fraction": 0.0}

    label = torch.arange(num_nodes, device=edge_index.device)
    if edge_index.numel():
        row, col = edge_index
        while True:
            nxt = label.clone()
            nxt.scatter_reduce_(0, row, label[col], reduce="amin")
            nxt.scatter_reduce_(0, col, label[row], reduce="amin")
            while True:                      # collapse chains of pointers
                jumped = nxt[nxt]
                if torch.equal(jumped, nxt):
                    break
                nxt = jumped
            if torch.equal(nxt, label):
                break
            label = nxt

    sizes = torch.bincount(label, minlength=num_nodes)
    sizes = sizes[sizes > 0]
    largest = int(sizes.max())
    return {
        "components": int(sizes.numel()),
        "isolated": int((sizes == 1).sum()),
        "largest": largest,
        "largest_fraction": largest / num_nodes,
    }
