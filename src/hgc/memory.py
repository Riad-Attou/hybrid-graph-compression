"""Peak training memory as a second budget.

Peak allocated GPU memory is a budget parallel to runtime, and disagreement
between the two budgets is treated as a result. They disagree, and the
disagreement is structural rather than incidental.

Peak *full-batch* training memory is dominated by terms in the node count --
principally the activations retained for the backward pass -- while the stored
sparse operator is a small share. Edge deletion can only attack that small
share. So the minimum reachable budget, which on the runtime budget tells you
when pure deletion is ineligible for a tight budget, inverts on the memory
budget: deletion becomes nearly powerless on a *sparse* graph rather than a
dense one.

===================  ==========  =============  ============
configuration        avg degree  runtime floor  memory floor
===================  ==========  =============  ============
ogbn-arxiv, depth 2        13.7         0.7343        0.9735
ogbn-arxiv, depth 4        13.7         0.7656        0.9880
Reddit, depth 2             492         0.0666        0.5034
===================  ==========  =============  ============

The MEMORY column is measured. This module's coefficients are fitted to
``train_peak_mb`` recorded during real training, and both endpoints exist:
Reddit's 0.5034 is 1396.58 MB against 2774.04 MB in one file, and ogbn-arxiv's
0.9735 is 1021.0 MB against 1048.8 MB in another. Peak memory at a matched
memory budget binds to within 0.26% over 32 arms.

The RUNTIME column is measured too, against real training steps; ``hgc.cost``
predicts 0.574, 0.613 and 0.032 instead. That model is fitted to a
forward-only layer microbenchmark and prices no constant term, so it places
the runtime floor far too low -- a training step keeps its
optimiser update and parameter gradients however few edges survive. Measured end
to end, ogbn-arxiv depth 2 is 28.02 against 38.16 ms and depth 4 is 88.47
against 115.56 ms, both endpoints in one session and reproduced with the budget
order reversed (agreement 0.34% and 1.02%). Reddit is 39.99 against 600.59 ms.
The layer price understates the arxiv floor by 16 percentage points.

``scripts/calibrate_runtime.py`` refits the runtime price against real training
steps and prints an end-to-end floor wherever both endpoints exist in one
source. Quote that; never quote a floor derived from the layer model.

Deleting every one of ogbn-arxiv's 1 157 799 edges moves peak training memory
from 1048.8 MB to 1021.0 MB -- 2.6%, against the 26.6% the same operation buys
on runtime (38.16 ms to 28.02 ms). The layer price would put the runtime figure
at 43%; the gap between the two budgets is real and large, a factor of ten.

WHY THE MODEL HAS THE FORM IT DOES. Peak memory decomposes into activations
(scaling with ``n * hidden * depth``), the stored operator (with ``m``), input
features (with ``n * d_in``), and a graph-independent remainder. But within one
architecture at fixed width and depth, every node-proportional term varies
along a single direction, so only their SUM is identified -- fitting them
separately produces large compensating coefficients that predict well in-sample
and mean nothing. Compression moves exactly along that direction, holding width
and depth fixed while reducing ``n``, so the identified sum is precisely what a
budget needs. The model is therefore affine in ``(n, m)`` per configuration,
which is also the form :func:`hgc.reduce.compress` requires.

The per-edge coefficient is a property of how the operator is stored rather
than of the graph: measured four times independently, across two workloads and
a fiftyfold density gap, at 24.0, 24.05, 24.30 and 24.6 MB per million edges.

SCOPE, which must travel with any use of this module. Full-batch training only:
under neighbour sampling the activations are per batch rather than per node and
none of this applies. Peak *allocated* memory, on the implementation that
reuses the symmetric operator in the backward pass -- ``models.spmm``. Readings
taken before that fix report roughly three times the memory at half the width
and must not be mixed into a fit. Coefficients are per (dataset, architecture,
width, depth): the residuals of a fit pooled across architectures are visibly
structured, GCN running +2 to +4% against SAGE's -4 to -13%.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

__all__ = ["MemoryModel", "MemoryFit", "fit", "model_memory_fn", "memory_floor",
           "floor_at_degree"]


@dataclass(frozen=True)
class MemoryModel:
    """Peak training memory in megabytes, affine in ``(n_nodes, n_edges)``.

    ``per_node`` is the identified sum of every node-proportional term at one
    width and depth: retained activations, input features, per-node
    temporaries. It is not decomposed further, because at fixed width and depth
    those terms are collinear and a decomposition would be arbitrary.
    ``per_edge`` prices the stored operator. ``const`` absorbs parameters,
    optimiser state and allocator workspace.

    A model is valid for one (architecture, width, depth); see the module
    docstring.
    """

    per_node: float
    per_edge: float
    const: float

    def __call__(self, n_nodes: int, n_edges: int) -> float:
        return self.per_node * n_nodes + self.per_edge * n_edges + self.const

    def summary(self) -> str:
        return (f"per_node={self.per_node * 1e3:.4f} kB  "
                f"per_edge={self.per_edge * 1e6:.2f} MB/Medge  "
                f"const={self.const:.1f} MB")


@dataclass(frozen=True)
class MemoryFit:
    model: MemoryModel
    median_ape: float
    worst_ape: float
    n_points: int


def fit(observed: Sequence[float],
        rows: Sequence[tuple[int, int]]) -> MemoryFit:
    """Fit against ``rows`` of ``(n_nodes, n_edges)`` at ONE configuration.

    Weighted so that the residual minimised is the *relative* one, the same
    discipline the runtime model uses: peak memory spans an order of magnitude
    across the configurations of interest, and an unweighted fit would optimise
    the largest graphs alone while the model is judged by relative error.
    """
    import numpy as np

    if len(observed) != len(rows):
        raise ValueError("observed and rows must have the same length")
    if len(rows) < 3:
        raise ValueError("need at least three points to fit three coefficients")

    design = np.array([[n, m, 1.0] for n, m in rows], dtype=float)
    y = np.asarray(observed, dtype=float)
    if (y <= 0).any():
        raise ValueError("peak memory readings must be positive")

    weight = 1.0 / y
    coef, *_ = np.linalg.lstsq(design * weight[:, None], y * weight, rcond=None)
    model = MemoryModel(*(float(c) for c in coef))
    ape = np.abs(design @ coef - y) / y
    return MemoryFit(model=model, median_ape=float(np.median(ape)),
                     worst_ape=float(ape.max()), n_points=len(rows))


def model_memory_fn(model: MemoryModel) -> Callable[[int, int, int], float]:
    """A ``cost_fn`` for :func:`hgc.reduce.compress` that prices memory.

    The point of this signature is that it is the one the runtime price already
    uses, so the closed-loop budget solver and the merge score bisect against
    memory with no change to ``reduce`` at all. That works because the price is
    affine in ``(n_nodes, n_edges)``, which is what lets those callers recover
    per-node and per-edge coefficients by unit differences exactly.

    The feature width is accepted and ignored: width and depth are fixed by the
    configuration the model was fitted at, as in :func:`hgc.cost.model_cost_fn`.
    """
    def price(n_nodes: int, n_edges: int, _d: int | None = None,
              _d_out: int | None = None) -> float:
        return model(n_nodes, n_edges)
    return price


def memory_floor(model: MemoryModel, n_nodes: int, n_edges: int) -> float:
    """Fraction of peak memory that survives deleting every edge.

    Below this ratio pure sparsification is *ineligible* for a memory budget,
    not merely worse -- the same meaning the term carries on the runtime budget
    in :func:`hgc.cost.sparsification_floor`, and the reason the two are
    reported as a pair.
    """
    full = model(n_nodes, n_edges)
    if full <= 0:
        raise ValueError("uncompressed memory must be positive")
    return model(n_nodes, 0) / full


def floor_at_degree(model: MemoryModel, n_nodes: int, degree: float) -> float:
    """The floor as a function of average degree, which is how to read it.

    The boundary is not a qualitative sparse/dense divide but a smooth curve:
    roughly 0.99 at degree 5, 0.90 at 54, 0.80 at 120 and 0.50 at 490. Reddit's
    average degree is 492 and its measured floor is 0.5034 -- a prediction made
    from ogbn-arxiv data alone, landing within 1% on a graph fifty times denser.
    """
    return memory_floor(model, n_nodes, int(n_nodes * degree / 2))
